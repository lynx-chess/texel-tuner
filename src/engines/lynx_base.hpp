#pragma once
#include <array>

constexpr int PSQTBucketCount = 12;

constexpr int psqtIndexCount = (64 * 6 - 16) * PSQTBucketCount * 2; // PSQT but removing pawns from 1 and 8 rank

/// [friend | enemy] x [P (squares 8-55) | N | B | R | Q | K] x [bucket] x [square]
constexpr int PSQTIndex(int friendEnemy, int piece, int bucket, int square)
{
    return (friendEnemy * (psqtIndexCount / 2)) +
           (piece == 0
                ? (48 * bucket) + square - 8
                : (48 * PSQTBucketCount) + (64 * PSQTBucketCount * (piece - 1)) + (64 * bucket) + square);
}

static_assert(PSQTIndex(0, 0, 0, 8) == 0);
static_assert(PSQTIndex(0, 0, PSQTBucketCount - 1, 55) + 1 == PSQTIndex(0, 1, 0, 0));
static_assert(PSQTIndex(0, 5, PSQTBucketCount - 1, 63) + 1 == PSQTIndex(1, 0, 0, 8));
static_assert(PSQTIndex(1, 5, PSQTBucketCount - 1, 63) + 1 == psqtIndexCount);

constexpr static std::array<int, 64> PSQTBucketLayout = {
    11, 10, 9, 8, 8, 9, 10, 11,
    11, 10, 9, 8, 8, 9, 10, 11,
    11, 10, 9, 8, 8, 9, 10, 11,
    11, 10, 9, 8, 8, 9, 10, 11,
    7, 6, 5, 4, 4, 5, 6, 7,
    7, 6, 5, 4, 4, 5, 6, 7,
    7, 6, 5, 4, 4, 5, 6, 7,
    3, 2, 1, 0, 0, 1, 2, 3, //
};

// Value to xor a square or a file with before using it as index of anything bucketed by that king:
// 7 (horizontal mirror) when the king is on files a-d, 0 otherwise.
// Files aren't affected by the vertical flip of black squares (^ 56), so it works for both white and black king squares
constexpr int PSQTMirrorMask(int kingSquare)
{
    return (kingSquare & 7) < 4 ? 7 : 0;
}
