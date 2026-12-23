#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <vector>

#define DG_HOST_ASSERT(cond) assert(cond)
#include <deep_gemm/scheduler/mega_moe/fixed_windows.cuh>
#include <deep_gemm/scheduler/mega_moe/inference.cuh>

using namespace deep_gemm::sched;

void check_plan(uint32_t tokens) {
    const ExpertPlan plan{tokens};
    std::vector<uint32_t> sizes, offsets;
    for (uint32_t offset = 0; offset < tokens;) {
        const auto left = tokens - offset;
        const auto size = left >= 256 ? 256u : left >= 128 ? 128u : std::min(left, 64u);
        assert(plan.offset(sizes.size()) == offset);
        for (uint32_t within = 0; within < size; ++ within)
            assert(plan.in_tile(offset + within) == within);
        offsets.push_back(offset);
        sizes.push_back(size);
        offset += size;
    }
    const uint32_t rows = sizes.size();
    assert(plan.rows() == rows and plan.offset(rows) == tokens);
    constexpr uint32_t pool = 79;
    uint32_t claims = 0;
    for (uint32_t row = 0; row < rows; ++ claims) {
        const bool short_tail = row + 3 == rows and sizes[row + 1] == 64 and sizes[row + 2] < 64;
        const bool paired = row + 1 < rows and not short_tail;
        const auto last = row + uint32_t(paired);
        const auto leading = paired ? sizes[row] : 0u;
        assert(plan.row(claims) == last and plan.leading_rows(last) == leading);
        const TaskInfo<false, true> task(BlockPhase::Linear1, 2, last, 7, pool + plan.offset(last) / 64,
                                         sizes[last], 10240, 7168, rows, plan.leading_rows(last));
        assert(task.expert_id() == 2 and task.shares_weight() == paired and task.leading_m() == leading);
        assert(task.max_rows() == sizes[row]);
        assert(task.use_extra_act_slot() == (leading == 256 and sizes[last] <= 64));
        if (paired) {
            const auto first = task.first_in_pair();
            assert(first.expert_id() == 2 and not first.shares_weight() and first.valid_m == leading);
            assert(first.m_block_idx == row and first.pool_block_idx == pool + offsets[row] / 64);
        }
        row = last + 1;
    }
    assert(plan.claims() == claims);
    assert(plan.packed_extent() == (((tokens + 63) / 64 << 16) | claims));
}

void check_queue(uint32_t claims, bool dense) {
    constexpr uint32_t first = 40, second = 28;
    std::vector<uint32_t> produced(claims), consumed(claims);
    uint32_t issued_first = 0, issued_second = 0;
    for (uint32_t index = 0; index < claims * (first + second); ++ index) {
        const auto task = expert_queue_ticket<first, second>(index, claims, dense);
        if (not dense)
            assert(task.linear1 == (index < claims * first));
        auto& issued = task.linear1 ? issued_first : issued_second;
        assert(task.index == issued);
        ++ issued;
        const auto ticket = task.linear1 ? expert_claim<first>(task.index, claims) : expert_claim<second>(task.index, claims);
        auto& next = (task.linear1 ? produced : consumed).at(ticket.claim);
        assert(ticket.column == next and next < (task.linear1 ? first : second));
        ++ next;
        if (not task.linear1)
            assert(produced[ticket.claim] == first);
    }
    assert(issued_first == first * claims and issued_second == second * claims);
}

struct Shape {
    uint32_t rows, tail;
    bool paired;
};

struct Footprint {
    uint32_t data, bytes, scale, words;

    bool overlaps(Footprint other) const {
        return (data < other.data + other.bytes and other.data < data + bytes) or
               (scale < other.scale + other.words and other.scale < scale + words);
    }

    static Footprint activation(uint32_t slot, uint32_t rows, uint32_t valid) {
        return {slot * (rows / 16), valid / 16, slot * (rows == 256 ? 4u : 2u), valid > 128 ? 4u : 2u};
    }

    static Footprint weight(uint32_t slot) {
        return {36 + slot * 16, 16, 18 + slot * 2, 2};
    }
};

struct Pipeline {
    using Slots = std::array<uint32_t, 9>;
    struct Stage {
        uint32_t slot, phase, weight;
    };
    FixedWindows activations, weights, consumer;
    Slots phases{}, last_weight{};
    uint32_t rows = 256, depth = 5, position = 0, previous_scale = 0;

    void check_scales(uint32_t begin, uint32_t end) {
        const auto issue = [&](uint32_t mask) {
            assert(mask and mask < 64 and not (previous_scale & mask));
            previous_scale = mask;
        };
        for (; begin + 3 <= end; begin += 3)
            for (uint32_t pair = 0; pair < 4; ++ pair)
                issue(7u << (3 * ExpertScaleSlots::k96(pair)));
        for (; begin < end; ++ begin)
            for (uint32_t chunk = 0; chunk < 4; ++ chunk)
                issue(1u << ExpertScaleSlots::k64(begin, chunk));
    }

    auto check_loaders(Shape shape, bool linear1, uint32_t next, bool extra) {
        std::array<Stage, 56> loaded{};
        for (bool weight : {false, true}) {
            auto& loader = weight ? weights : activations;
            auto expected_phase = phases;
            uint32_t live = next == depth ? 0u : (1u << depth) - 1;
            auto expected_live = live;
            uint32_t issued = 0, waited = 9;
            const auto wait = [&](uint32_t slot, uint32_t phase) {
                assert(phase == (expected_phase.at(slot) ^ 1u));
                assert(slot == loader.slot or (live & (1u << slot)));
                live &= ~(1u << slot);
                waited = slot;
            };
            loader.prepare(shape.rows, wait, weight, weight ? 0u : shape.tail);
            loader.visit(linear1, shape.paired, [&](uint32_t begin, uint32_t end, bool, bool) {
                auto cursor = begin;
                loader.load(begin, end, [&](uint32_t block) {
                    assert(block == cursor and block < end);
                    ++ cursor;
                    const auto slot = loader.slot;
                    assert(waited == slot and loader.phase == expected_phase.at(slot));
                    expected_phase[slot] ^= 1u;
                    waited = 9;
                    auto& stage = loaded.at(issued);
                    if (weight) {
                        assert(stage.slot == slot and stage.phase == loader.phase);
                        stage.weight = loader.weight_slot();
                    } else {
                        stage = {slot, loader.phase, 0};
                    }
                    ++ issued;
                    if (issued > FixedWindows::kTransitionStages) {
                        assert(live == 0);
                        return;
                    }
                    const auto write = weight ? Footprint::weight(loader.weight_slot()) :
                                                Footprint::activation(slot, shape.rows, shape.tail);
                    expected_live &= ~(1u << slot);
                    for (uint32_t old = 0; old < depth; ++ old) {
                        if (write.overlaps(Footprint::activation(old, rows, rows)))
                            expected_live &= ~(1u << old);
                        if (live & (1u << old)) {
                            assert(expected_live & (1u << old));
                            assert(not write.overlaps(Footprint::weight(last_weight[old])));
                        }
                    }
                    assert(weight or live == expected_live);
                }, wait);
                assert(cursor == end and live == 0);
            }, extra);
            assert(issued == (linear1 ? 28u : 20u) * (1u + shape.paired));
        }
        return loaded;
    }

    void run(Shape shape, bool linear1) {
        const auto blocks = linear1 ? 28u : 20u;
        const auto next = shape.rows == 256 ? 5u : shape.rows == 128 ? 7u : 9u;
        const bool extra = shape.rows == 256 and shape.tail <= 64;
        const auto loaded = check_loaders(shape, linear1, next, extra);
        auto base = consumer.weight_slot();
        if (depth != next) {
            position = 0;
            if (base < 3 or base > 7)
                base = 3;
        }
        depth = next;
        rows = shape.rows;
        const auto weight_depth = std::max(6u, depth);
        const auto offset = 9 - weight_depth;
        consumer.prepare(rows, [](uint32_t, uint32_t) {});
        assert(consumer.act_depth() == depth and consumer.weight_depth() == weight_depth);
        Slots resident{}, last_read{}, release{};
        uint32_t consumed = 0, retired = 0, progress[2]{}, extra_uses = 0;
        const bool full = shape.paired and shape.tail == 256;
        uint32_t owner = not linear1, active = 0, saved = 0, switches = 0;
        consumer.visit(linear1, shape.paired, [&](uint32_t begin, uint32_t end, bool replay, bool final) {
            assert(begin == progress[replay] and end > begin and final == (end == blocks));
            assert(begin % 3 == 0 and (final or end % 3 == 0));
            assert(not shape.paired or end - begin <= weight_depth);
            progress[replay] = end;
            check_scales(begin, end);
            const bool leading = consumer.load_leading(linear1, begin, replay, full);
            if (full) {
                assert(leading == (owner == 0) and active == begin);
                assert(not final or owner == uint32_t(replay));
                active = end;
                if (not replay) {
                    std::swap(active, saved);
                    owner ^= 1u;
                    ++ switches;
                }
            } else if (shape.paired) {
                assert(leading == replay);
            }
            const auto span = extra and not replay and end - begin == 6 ? 6u : depth;
            for (auto block = begin; block < end; ++ block) {
                const auto weight = offset + (base - offset + block) % weight_depth;
                const auto& stage = loaded.at(consumed);
                assert(stage.slot == position and stage.phase == phases.at(position) and stage.weight == weight);
                assert(consumer.slot == position and consumer.phase == stage.phase);
                assert(consumer.weight_slot() == weight);
                const auto act = Footprint::activation(position, rows, replay ? rows : shape.tail);
                assert(not act.overlaps(Footprint::weight(offset)));
                retired = std::max(retired, release[position]);
                assert(replay or last_read[weight] <= retired);
                assert(resident[weight] == (replay ? block + 1 : 0));
                resident[weight] = shape.paired and not replay ? block + 1 : 0;
                ++ consumed;
                release[position] = last_read[weight] = consumed;
                last_weight[position] = weight;
                phases[position] ^= 1u;
                extra_uses += position == depth;
                position = (position + 1) % span;
                consumer.advance();
            }
        }, extra);
        assert(progress[0] == blocks and progress[1] == (shape.paired ? blocks : 0));
        assert(extra_uses == (extra ? (linear1 ? 4u : 2u) : 0u));
        assert(resident == Slots{} and consumer.slot == position);
        assert(consumer.weight_slot() == offset + (base - offset + blocks) % weight_depth);
        for (const auto& loader : {activations, weights}) {
            assert(loader.slot == position and loader.phase == phases[position]);
            assert(loader.weight_slot() == consumer.weight_slot());
        }
        if (full) {
            assert(active == blocks and saved == blocks);
            assert(switches == (linear1 ? 5u : 4u) and switches == consumer.intermediate_swaps(linear1) + 1);
        }
    }
};

void check_depth_transitions(const Pipeline& previous, uint32_t steps) {
    constexpr Shape shapes[] = {
        {256, 256, false}, {256, 256, true}, {128, 128, false}, {128, 128, true},
        {64, 64, false}, {64, 64, true}, {256, 64, true}, {256, 128, true}, {128, 16, true}
    };
    for (const auto shape : shapes) {
        for (bool linear1 : {false, true}) {
            auto pipeline = previous;
            pipeline.run(shape, linear1);
            if (steps > 1)
                check_depth_transitions(pipeline, steps - 1);
        }
    }
}

void check_tmem_handoff(uint32_t width, uint32_t bank) {
    constexpr uint32_t overlap = 80, gap = 256 - overlap;
    const auto handoff = ExpertPlan::handoff_stores(width, overlap);
    assert(handoff == (width == 16 ? 3u : 2u));
    for (uint32_t index = 0; index < 256 / width; ++ index) {
        const auto step = index / 2, group = index % 2;
        const auto row = ExpertPlan::store_row(step, width, group * 128, group, bank, true);
        assert(row == (bank ? index * width : 256 - (index + 1) * width));
        const auto column = bank * gap + row;
        assert(step < handoff or column + width <= gap or column >= 256);
    }
}

int main() {
    for (uint32_t tokens = 0; tokens <= 4096; ++ tokens)
        check_plan(tokens);
    for (uint32_t claims = 1; claims <= 128; ++ claims) {
        check_queue(claims, false);
        check_queue(claims, true);
    }
    check_queue(65535, true);
    check_depth_transitions({}, 4);
    for (auto width : {16u, 32u})
        for (auto bank : {0u, 1u})
            check_tmem_handoff(width, bank);
}
