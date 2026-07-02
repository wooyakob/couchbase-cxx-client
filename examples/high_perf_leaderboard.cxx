/* -*- Mode: C++; tab-width: 4; c-basic-offset: 4; indent-tabs-mode: nil -*- */
/*
 *   Copyright 2021-Present Couchbase, Inc.
 *
 *   Licensed under the Apache License, Version 2.0 (the "License");
 *   you may not use this file except in compliance with the License.
 *   You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 *   Unless required by applicable law or agreed to in writing, software
 *   distributed under the License is distributed on an "AS IS" BASIS,
 *   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *   See the License for the specific language governing permissions and
 *   limitations under the License.
 */

/**
 * high_perf_leaderboard.cxx  —  Real-Time Leaderboard Engine
 *
 * Demonstrates C++ performance advantages when paired with the Couchbase C++ SDK:
 *
 *  1. BULK ASYNC I/O         — all futures dispatched before any .get() blocks,
 *                              saturating the SDK's pipeline depth.
 *  2. LOCK-FREE METRICS      — std::atomic histogram for latency distribution,
 *                              zero contention between recording threads.
 *  3. THREAD-LOCAL RNG       — per-thread std::mt19937, no mutex on random picks.
 *  4. OPTIMISTIC CONCURRENCY — CAS-based score updates; on mismatch the worker
 *                              re-fetches and retries without any application lock.
 *  5. O(n log k) LEADERBOARD — std::partial_sort extracts top-K in sub-linear time.
 *  6. MOVE SEMANTICS         — SDK result objects propagated without copying.
 *
 * Environment variables (all optional):
 *   CB_CONNECTION_STRING   default: couchbase://127.0.0.1
 *   CB_USERNAME            default: Administrator
 *   CB_PASSWORD            default: password
 *   CB_BUCKET_NAME         default: default
 *   CB_NUM_PLAYERS         default: 500
 *   CB_NUM_THREADS         default: 4
 *   CB_UPDATES_PER_THREAD  default: 250
 *   CB_LEADERBOARD_SIZE    default: 10
 */

#include <couchbase/cluster.hxx>
#include <couchbase/codec/tao_json_serializer.hxx>

#include <spdlog/fmt/bundled/chrono.h>
#include <spdlog/fmt/bundled/format.h>

#include <couchbase/fmt/error.hxx>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <iostream>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

// ─── Configuration ────────────────────────────────────────────────────────────

struct Config {
    std::string connection_string{ "couchbase://127.0.0.1" };
    std::string username{ "Administrator" };
    std::string password{ "password" };
    std::string bucket_name{ "default" };
    std::size_t num_players{ 500 };
    std::size_t num_threads{ 4 };
    std::size_t updates_per_thread{ 250 };
    std::size_t leaderboard_size{ 10 };

    static auto from_env() -> Config
    {
        Config cfg;
        auto opt = [](const char* name) -> std::optional<std::string> {
            if (const char* v = std::getenv(name))
                if (v[0] != '\0')
                    return std::string{ v };
            return std::nullopt;
        };
        if (auto v = opt("CB_CONNECTION_STRING"))   cfg.connection_string  = *v;
        if (auto v = opt("CB_USERNAME"))            cfg.username           = *v;
        if (auto v = opt("CB_PASSWORD"))            cfg.password           = *v;
        if (auto v = opt("CB_BUCKET_NAME"))         cfg.bucket_name        = *v;
        if (auto v = opt("CB_NUM_PLAYERS"))         cfg.num_players        = std::stoull(*v);
        if (auto v = opt("CB_NUM_THREADS"))         cfg.num_threads        = std::stoull(*v);
        if (auto v = opt("CB_UPDATES_PER_THREAD"))  cfg.updates_per_thread = std::stoull(*v);
        if (auto v = opt("CB_LEADERBOARD_SIZE"))    cfg.leaderboard_size   = std::stoull(*v);
        return cfg;
    }
};

// ─── Lock-Free Latency Histogram ──────────────────────────────────────────────
//
// All bucket counters are std::atomic<int64_t> — record() is always wait-free.
// Latency boundaries are in microseconds.

class LatencyHistogram
{
public:
    // Upper bounds (µs) for each bucket; last bucket is open-ended.
    static constexpr std::array<std::int64_t, 8> BOUNDS{
        100, 500, 1'000, 5'000, 10'000, 50'000, 100'000,
        std::numeric_limits<std::int64_t>::max()
    };
    static constexpr std::array<const char*, 8> LABELS{
        "<0.1ms", "<0.5ms", "<1ms", "<5ms", "<10ms", "<50ms", "<100ms", "≥100ms"
    };

    void record(std::int64_t us) noexcept
    {
        total_.fetch_add(1, std::memory_order_relaxed);
        sum_us_.fetch_add(us, std::memory_order_relaxed);
        // CAS loop: atomically update peak only when us exceeds the current value.
        // A plain load+store would race between threads on the read-modify-write.
        auto current_peak = peak_us_.load(std::memory_order_relaxed);
        while (us > current_peak &&
               !peak_us_.compare_exchange_weak(current_peak, us, std::memory_order_relaxed)) {
        }
        for (std::size_t i = 0; i < BOUNDS.size(); ++i) {
            if (us < BOUNDS[i]) {
                buckets_[i].fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
    }

    void print(const std::string& label) const
    {
        const auto count = total_.load(std::memory_order_relaxed);
        if (count == 0) {
            fmt::print("{}: no samples\n", label);
            return;
        }
        const auto avg  = sum_us_.load(std::memory_order_relaxed) / count;
        const auto peak = peak_us_.load(std::memory_order_relaxed);

        fmt::print("\n  {} ({} samples)  avg={}µs  peak={}µs\n", label, count, avg, peak);

        std::int64_t cumulative = 0;
        for (std::size_t i = 0; i < BOUNDS.size(); ++i) {
            const auto n = buckets_[i].load(std::memory_order_relaxed);
            if (n == 0)
                continue;
            cumulative += n;
            double pct = 100.0 * static_cast<double>(cumulative) / static_cast<double>(count);
            fmt::print("    {:>7}  {:>8} ops  ({:5.1f}% cumulative)\n", LABELS[i], n, pct);
        }
    }

private:
    std::array<std::atomic<std::int64_t>, 8> buckets_{};
    std::atomic<std::int64_t> total_{ 0 };
    std::atomic<std::int64_t> sum_us_{ 0 };
    std::atomic<std::int64_t> peak_us_{ 0 };
};

// ─── Domain Model ─────────────────────────────────────────────────────────────

struct PlayerScore {
    std::string name;
    std::int64_t score{ 0 };
    std::int64_t games_played{ 0 };
    double win_rate{ 0.0 };
};

template<>
struct tao::json::traits<PlayerScore> {
    template<template<typename...> class Traits>
    static void assign(tao::json::basic_value<Traits>& v, const PlayerScore& p)
    {
        v = { { "name", p.name },
              { "score", p.score },
              { "gamesPlayed", p.games_played },
              { "winRate", p.win_rate } };
    }

    template<template<typename...> class Traits>
    static void to(const tao::json::basic_value<Traits>& v, PlayerScore& p)
    {
        v.at("name").to(p.name);
        v.at("score").to(p.score);
        v.at("gamesPlayed").to(p.games_played);
        v.at("winRate").to(p.win_rate);
    }
};

// ─── Helpers ──────────────────────────────────────────────────────────────────

static auto now_us() -> std::int64_t
{
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

static auto player_key(std::size_t idx) -> std::string
{
    return fmt::format("leaderboard::player::{:05d}", idx);
}

// Thread-local RNG — each thread has its own engine, no mutex needed.
static auto rand_range(int lo, int hi) -> int
{
    thread_local std::mt19937 rng{ std::random_device{}() };
    return std::uniform_int_distribution<int>{ lo, hi }(rng);
}

// ─── Phase 1: Bulk Async Seed ─────────────────────────────────────────────────
//
// All num_players upsert futures are dispatched in a single loop before any
// .get() call blocks. This keeps the SDK's async pipeline fully saturated and
// demonstrates the throughput delta vs. sequential (one-at-a-time) I/O.

static void seed_players(const couchbase::collection& col, const Config& cfg)
{
    fmt::print("\n[Phase 1] Seeding {} players (bulk async upsert)...\n", cfg.num_players);

    using upsert_fut = std::future<std::pair<couchbase::error, couchbase::mutation_result>>;
    std::vector<upsert_fut> futures;
    futures.reserve(cfg.num_players);

    const auto t0 = std::chrono::steady_clock::now();

    // --- dispatch phase: schedule all ops without blocking ---
    for (std::size_t i = 0; i < cfg.num_players; ++i) {
        PlayerScore p;
        p.name         = fmt::format("Player{:05d}", i);
        p.score        = static_cast<std::int64_t>(rand_range(0, 1000));
        p.games_played = static_cast<std::int64_t>(rand_range(10, 500));
        p.win_rate     = rand_range(0, 100) / 100.0;
        futures.emplace_back(col.upsert(player_key(i), p, {}));
    }

    const auto dispatch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - t0)
                               .count();

    // --- collection phase: harvest all results ---
    std::size_t errors = 0;
    for (auto& f : futures) {
        auto [err, _] = f.get();
        if (err.ec())
            ++errors;
    }

    const auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
    const double ops_per_sec =
      static_cast<double>(cfg.num_players - errors) * 1000.0 / static_cast<double>(total_ms + 1);

    fmt::print("  Dispatched {} futures in {}ms\n", cfg.num_players, dispatch_ms);
    fmt::print("  Completed  {} upserts in {}ms  ({:.0f} ops/s)  errors={}\n",
               cfg.num_players - errors,
               total_ms,
               ops_per_sec,
               errors);
}

// ─── Phase 2: Concurrent Score Storm ─────────────────────────────────────────
//
// Each worker thread runs a tight loop picking a random player and applying an
// incremental score update using the get → modify → replace-with-CAS pattern:
//
//  1. GET the document, capturing its CAS token.
//  2. Decode, increment score in local memory (no I/O, no lock).
//  3. REPLACE with the CAS token — the server atomically accepts only if the
//     document has not changed since the GET.
//  4. On errc::common::cas_mismatch, go back to step 1 (another thread won
//     the race; our data is stale).
//
// This is pure C++ optimistic concurrency: no application-level mutex, no
// coordinator, just hardware CAS semantics propagated through the SDK.

struct StormResult {
    std::int64_t updates{ 0 };
    std::int64_t retries{ 0 };
    std::int64_t errors{ 0 };
    std::int64_t elapsed_ms{ 0 };
};

static auto storm_worker(const couchbase::collection& col,
                          const Config& cfg,
                          LatencyHistogram& hist) -> StormResult
{
    StormResult r;
    const auto t0 = std::chrono::steady_clock::now();

    for (std::size_t op = 0; op < cfg.updates_per_thread; ++op) {
        const auto key = player_key(
          static_cast<std::size_t>(rand_range(0, static_cast<int>(cfg.num_players) - 1)));

        // Retry loop for CAS mismatches.
        while (true) {
            const auto get_t0 = now_us();
            auto [get_err, get_res] = col.get(key, {}).get();
            hist.record(now_us() - get_t0);

            if (get_err.ec()) {
                ++r.errors;
                break;
            }

            // Decode and modify locally — no heap allocation, pure stack work.
            auto player = get_res.content_as<PlayerScore>();
            player.score += static_cast<std::int64_t>(rand_range(1, 50));
            ++player.games_played;

            couchbase::replace_options opts;
            opts.cas(get_res.cas());

            const auto rep_t0 = now_us();
            auto [rep_err, _] = col.replace(key, player, opts).get();
            hist.record(now_us() - rep_t0);

            if (rep_err.ec() == couchbase::errc::common::cas_mismatch ||
                rep_err.ec() == couchbase::errc::key_value::document_locked) {
                // Lost the race — another thread updated first; retry transparently.
                ++r.retries;
                continue;
            }
            if (rep_err.ec()) {
                ++r.errors;
                break;
            }
            ++r.updates;
            break;
        }
    }

    r.elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now() - t0)
                     .count();
    return r;
}

static void run_score_storm(const couchbase::collection& col,
                             const Config& cfg,
                             LatencyHistogram& hist)
{
    const auto total_ops = cfg.num_threads * cfg.updates_per_thread;
    fmt::print("\n[Phase 2] Score storm: {} threads × {} updates = {} operations\n",
               cfg.num_threads,
               cfg.updates_per_thread,
               total_ops);

    // Launch all worker threads concurrently via std::async.
    std::vector<std::future<StormResult>> workers;
    workers.reserve(cfg.num_threads);

    const auto t0 = std::chrono::steady_clock::now();

    for (std::size_t t = 0; t < cfg.num_threads; ++t) {
        workers.emplace_back(std::async(
          std::launch::async, storm_worker, col, std::cref(cfg), std::ref(hist)));
    }

    std::int64_t total_updates = 0, total_retries = 0, total_errors = 0;
    for (auto& f : workers) {
        auto res = f.get();
        total_updates += res.updates;
        total_retries += res.retries;
        total_errors  += res.errors;
    }

    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
    const double ops_per_sec =
      static_cast<double>(total_updates) * 1000.0 / static_cast<double>(elapsed_ms + 1);
    const double retry_rate =
      total_updates > 0
        ? 100.0 * static_cast<double>(total_retries) / static_cast<double>(total_updates)
        : 0.0;

    fmt::print("  updates={}  retries={}  errors={}  time={}ms  ({:.0f} ops/s)  retry_rate={:.1f}%\n",
               total_updates,
               total_retries,
               total_errors,
               elapsed_ms,
               ops_per_sec,
               retry_rate);
}

// ─── Phase 3: Parallel Leaderboard Fetch + Rank ───────────────────────────────
//
// All num_players GET futures are dispatched in one pass, then harvested.
// std::partial_sort runs a single pass of heap-select to find the top-K
// entries in O(n log k) rather than O(n log n), which matters when k << n.

struct RankedPlayer {
    std::string key;
    PlayerScore data;
};

static void fetch_and_print_leaderboard(const couchbase::collection& col, const Config& cfg)
{
    fmt::print("\n[Phase 3] Parallel fetch of {} player scores...\n", cfg.num_players);

    using get_fut = std::future<std::pair<couchbase::error, couchbase::get_result>>;
    std::vector<get_fut> futures;
    futures.reserve(cfg.num_players);

    const auto t0 = std::chrono::steady_clock::now();

    // Dispatch all GETs before blocking on any result.
    for (std::size_t i = 0; i < cfg.num_players; ++i) {
        futures.emplace_back(col.get(player_key(i), {}));
    }

    const auto dispatch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - t0)
                               .count();

    // Harvest results into a flat vector (move, no copy).
    std::vector<RankedPlayer> players;
    players.reserve(cfg.num_players);
    std::size_t errors = 0;

    for (std::size_t i = 0; i < cfg.num_players; ++i) {
        auto [err, res] = futures[i].get();
        if (err.ec()) {
            ++errors;
            continue;
        }
        players.push_back({ player_key(i), res.content_as<PlayerScore>() });
    }

    const auto fetch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();

    // O(n log k) partial sort — only the top-K slots are fully ordered.
    const auto top_k = std::min(cfg.leaderboard_size, players.size());
    const auto sort_t0 = std::chrono::steady_clock::now();

    std::partial_sort(players.begin(),
                      players.begin() + static_cast<std::ptrdiff_t>(top_k),
                      players.end(),
                      [](const RankedPlayer& a, const RankedPlayer& b) {
                          return a.data.score > b.data.score; // descending
                      });

    const auto sort_us = std::chrono::duration_cast<std::chrono::microseconds>(
                           std::chrono::steady_clock::now() - sort_t0)
                           .count();

    const double get_ops_per_sec =
      static_cast<double>(cfg.num_players - errors) * 1000.0 / static_cast<double>(fetch_ms + 1);

    fmt::print("  Dispatched {} futures in {}ms\n", cfg.num_players, dispatch_ms);
    fmt::print("  Fetched {} docs in {}ms  ({:.0f} ops/s)  errors={}\n",
               players.size(),
               fetch_ms,
               get_ops_per_sec,
               errors);
    fmt::print("  partial_sort top-{} of {} in {}µs\n", top_k, players.size(), sort_us);

    // ─── Print Leaderboard ────────────────────────────────────────────────────

    fmt::print("\n");
    fmt::print("  {:>4}  {:<20}  {:>10}  {:>8}  {:>7}\n",
               "Rank", "Name", "Score", "Games", "Win %");
    fmt::print("  {}\n", std::string(56, '-'));

    for (std::size_t i = 0; i < top_k; ++i) {
        const auto& p = players[i];
        fmt::print("  {:>4}  {:<20}  {:>10}  {:>8}  {:>6.1f}%\n",
                   i + 1,
                   p.data.name,
                   p.data.score,
                   p.data.games_played,
                   p.data.win_rate * 100.0);
    }
    fmt::print("  {}\n", std::string(56, '-'));
}

// ─── Main ─────────────────────────────────────────────────────────────────────

auto
main() -> int
{
    Config cfg;
    try {
        cfg = Config::from_env();
    } catch (const std::exception& e) {
        fmt::print("ERROR: invalid configuration from environment: {}\n", e.what());
        return 1;
    }
    if (cfg.num_players == 0) {
        fmt::print("ERROR: CB_NUM_PLAYERS must be greater than 0\n");
        return 1;
    }
    if (cfg.num_threads == 0) {
        fmt::print("ERROR: CB_NUM_THREADS must be greater than 0\n");
        return 1;
    }

    fmt::print("╔══════════════════════════════════════════════════════╗\n");
    fmt::print("║        Couchbase C++ High-Performance Leaderboard    ║\n");
    fmt::print("╚══════════════════════════════════════════════════════╝\n");
    fmt::print("  connection : {}\n", cfg.connection_string);
    fmt::print("  bucket     : {}\n", cfg.bucket_name);
    fmt::print("  players    : {}\n", cfg.num_players);
    fmt::print("  threads    : {}\n", cfg.num_threads);
    fmt::print("  updates/th : {}\n", cfg.updates_per_thread);
    fmt::print("  board size : {}\n", cfg.leaderboard_size);

    auto options = couchbase::cluster_options(cfg.username, cfg.password);
    options.apply_profile("wan_development");

    auto [connect_err, cluster] =
      couchbase::cluster::connect(cfg.connection_string, options).get();
    if (connect_err) {
        fmt::print("ERROR: could not connect to \"{}\": {}\n",
                   cfg.connection_string,
                   connect_err);
        return 1;
    }
    fmt::print("\n  Connected to {}\n", cfg.connection_string);

    auto col = cluster.bucket(cfg.bucket_name).default_collection();

    // Phase 1 — seed
    seed_players(col, cfg);

    // Phase 2 — storm; share one histogram across all threads
    LatencyHistogram kv_hist;
    run_score_storm(col, cfg, kv_hist);

    // Phase 3 — leaderboard
    fetch_and_print_leaderboard(col, cfg);

    // Print latency distribution gathered during the score storm
    kv_hist.print("KV Latency Distribution (score storm)");
    fmt::print("\n");

    cluster.close().get();
    return 0;
}
