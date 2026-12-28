#ifndef LYNX_H
#define LYNX_H 1

#define TAPERED 1

#include "../base.h"
#include "../config.h"
#include "../external/chess.hpp"
#include "../external/builtin.hpp"

#include "./lynx_constants.hpp"
#include "./lynx_tunable.hpp"
#include "./lynx_tunable_eval_terms.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <string>
#include <vector>

using u64 = uint64_t;

constexpr int enemyKingBaseIndex = psqtIndexCount / 2;
constexpr int maxKingDanger = 2048;

const static size_t numKingDangerParameters = KingDangerPawnRingAttack.tunableSize +
                                              KingDangerKnightRingAttack.tunableSize +
                                              KingDangerBishopRingAttack.tunableSize +
                                              KingDangerRookRingAttack.tunableSize +
                                              KingDangerQueenRingAttack.tunableSize +
                                              KingDangerWeakRingSquare.tunableSize +
                                              KingDangerFlankAttack.tunableSize +
                                              KingDangerFlankDoubleAttack.tunableSize +
                                              KingDangerFlankDefense.tunableSize +
                                              KingDangerFlankDoubleDefense.tunableSize +
                                              KingDangerNoQueen.tunableSize +
                                              KingDangerSafeCheck.tunableSize +
                                              KingDangerUnsafeCheck.tunableSize;

const static size_t numParameters = psqtIndexCount +
                                    // DoubledPawnPenalty.size
                                    KingShieldBonus.size +
                                    KingShieldNonAttackedBonus.size +
                                    BishopPairBonus.size +
                                    BishopCorneredPenalty.size +
                                    BishopCorneredAndBlockedPenalty.size +
                                    BishopInUnblockedLongDiagonalBonus.size +
                                    PieceAttackedByPawnPenalty.size +
                                    PawnKingRingAttacksBonus.size +   // 3
                                    KnightKingRingAttacksBonus.size + // 3
                                    KnightOutpostBonus.size +
                                    KnightReachableOutpostBonus.size +
                                    BishopKingRingAttacksBonus.size + // 3
                                    RookKingRingAttacksBonus.size +   // 5
                                    QueenKingRingAttacksBonus.size +  // 6
                                    PawnPushThreatBonus.size +        // 6

                                    // Arrays
                                    PassedPawnPushBonus.tunableSize +       // 6
                                    PieceProtectedByPawnBonus.tunableSize + // 5, removing king
                                    IsolatedPawnPenalty.tunableSize +       // 8, files
                                    DoubledPawnPenalty.tunableSize +        // 8, files
                                    PawnPhalanxBonus.tunableSize +          // 6
                                    ConnectedRooksBonus.tunableSize +
                                    PawnIslandsBonus.tunableSize +
                                    BadBishop_SameColorPawnsPenalty.tunableSize +
                                    BadBishop_BlockedCentralPawnsPenalty.tunableSize +
                                    SafeCheckBonus.tunableSize +
                                    UnsafeCheckBonus.tunableSize +
                                    FriendlyKingDistanceToPassedPawnBonus.tunableSize + // 7, removing start
                                    EnemyKingDistanceToPassedPawnPenalty.tunableSize +  // 7, removing start
                                    BackwardsPawnPenalty.tunableSize +                  // 7, removing start
                                    VirtualKingMobilityBonus.tunableSize +              // 28
                                    KnightMobilityBonus.tunableSize +                   // 9
                                    BishopMobilityBonus.tunableSize +                   // 14, removing end
                                    RookMobilityBonus.tunableSize +                     // 15
                                    QueenMobilityBonus.tunableSize +
                                    KingMobilityBonus.tunableSize +
                                    KnightThreatsBonus.tunableSize +
                                    KnightThreatsBonus_Defended.tunableSize +
                                    BishopThreatsBonus.tunableSize +
                                    BishopThreatsBonus_Defended.tunableSize +
                                    RookThreatsBonus.tunableSize +
                                    RookThreatsBonus_Defended.tunableSize +
                                    QueenThreatsBonus.tunableSize +
                                    QueenThreatsBonus_Defended.tunableSize +
                                    KingThreatsBonus.tunableSize +
                                    KingThreatsBonus_Defended.tunableSize +

                                    // Bucketed arrays
                                    PassedPawnBonus.size +                    // PSQTBucketCount * 6, removing 1 rank values
                                    PassedPawnEnemyBonus.size +               // PSQTBucketCount * 6, removing 1 rank values
                                    PassedPawnNoEnemiesAheadBonus.size +      // PSQTBucketCount * 6, removing 1 rank values
                                    PassedPawnNoEnemiesAheadEnemyBonus.size + // PSQTBucketCount * 6, removing 1 rank values
                                    OpenFileKingPenalty.size +
                                    SemiOpenFileKingPenalty.size +
                                    OpenFileRookBonus.size +
                                    SemiOpenFileRookBonus.size +
                                    OpenFileRookEnemyBonus.size +
                                    SemiOpenFileRookEnemyBonus.size +

                                    numKingDangerParameters;

class Lynx
{

public:
    constexpr static tune_t preferred_k = 2.5;
    constexpr static int32_t max_epoch = 5001;
    constexpr static bool retune_from_zero = true;
    constexpr static bool enable_qsearch = false;
    constexpr static bool filter_in_check = false;
    constexpr static tune_t initial_learning_rate = 1;
    constexpr static int32_t learning_rate_drop_interval = 10000;
    constexpr static tune_t learning_rate_drop_ratio = 1;
    constexpr static bool adam_bias_correction = false;
    constexpr static int32_t king_danger_start_epoch = 0;

    // L-BFGS stops when it converges, usually after 300-500 iterations. 0 = Adam, with the settings above
    constexpr static int32_t lbfgs_max_iterations = 1000;

    // With L-BFGS, the values of get_related_values() are pulled towards what the rest of their table suggests,
    // since many of them don't appear in enough positions to be fitted on their own.
    // It's how much they are expected to differ from that: the lower, the stronger the pull. 0 = disabled
    constexpr static tune_t expected_deviation = 15;

    constexpr static bool includes_additional_score = false;
    // constexpr static bool includes_additional_score = true;
    constexpr static bool supports_external_chess_eval = true;

    // King danger: activation(danger of the black king) - activation(danger of the white king), only in the midgame.
    // Quadratic when there's danger, linear when it's negative.
    // Same function as KingDangerActivation in the engine, without its cap, which regular positions don't reach
    static int32_t king_danger_index() { return static_cast<int32_t>(numParameters - numKingDangerParameters); }
    static tune_t king_danger_activation(tune_t danger) { return danger * (128 + std::max<tune_t>(danger, 0)) / 1024; }
    static tune_t king_danger_derivative(tune_t danger) { return (128 + (2 * std::max<tune_t>(danger, 0))) / 1024; }

    // Tables with a row per king bucket, and lists that depend on a number of squares
    static std::vector<ParameterTable> get_related_values()
    {
        std::vector<ParameterTable> tables;
        for (int friendEnemy = 0; friendEnemy < 2; ++friendEnemy)
        {
            for (int piece = 0; piece < 6; ++piece)
            {
                tables.push_back({PSQTIndex(friendEnemy, piece, 0, piece == 0 ? 8 : 0), PSQTBucketCount, piece == 0 ? 48 : 64});
            }
        }
        for (auto *term : {&OpenFileKingPenalty, &SemiOpenFileKingPenalty,
                           &PassedPawnBonus, &PassedPawnEnemyBonus, &PassedPawnNoEnemiesAheadBonus, &PassedPawnNoEnemiesAheadEnemyBonus,
                           &OpenFileRookBonus, &SemiOpenFileRookBonus, &OpenFileRookEnemyBonus, &SemiOpenFileRookEnemyBonus})
        {
            tables.push_back({term->index(0, 0), PSQTBucketCount, term->bucketTunableSize});
        }
        for (auto *term : {&KnightMobilityBonus, &BishopMobilityBonus, &RookMobilityBonus, &QueenMobilityBonus, &KingMobilityBonus, &VirtualKingMobilityBonus})
        {
            tables.push_back({term->index, 1, term->tunableSize});
        }
        return tables;
    }

    static parameters_t get_initial_parameters()
    {
        parameters_t result{};

        assert(MiddleGamePositionalWhiteTables.size() == 2);
        assert(MiddleGamePositionalWhiteTables[0].size() == 6);
        assert(MiddleGamePositionalWhiteTables[1].size() == 6);

        assert(EndGamePositionalWhiteTables.size() == 2);
        assert(EndGamePositionalWhiteTables[0].size() == 6);
        assert(EndGamePositionalWhiteTables[1].size() == 6);

        for (int friendEnemy = 0; friendEnemy < 2; ++friendEnemy)
        {
            for (int bucket = 0; bucket < PSQTBucketCount; ++bucket)
            {
                for (int p = 0; p < 6; ++p)
                {
                    for (int sq = 0; sq < 64; ++sq)
                    {
                        assert(MiddleGamePositionalTables(friendEnemy, bucket, p, sq) == MiddleGamePositionalWhiteTables[friendEnemy][p][bucket][sq]);
                        assert(MiddleGamePositionalTables(friendEnemy, bucket, p + 6, sq) == -MiddleGamePositionalWhiteTables[friendEnemy][p][bucket][sq ^ 56]);
                        assert(MiddleGamePositionalTables(friendEnemy, bucket, p, sq) == -MiddleGamePositionalTables(friendEnemy, bucket, p + 6, sq ^ 56));
                    }
                }
            }
        }

        auto add_piece_values = [&](int friendEnemy, int piece, int start, int end, bool addPieceValue)
        {
            for (int bucket = 0; bucket < PSQTBucketCount; ++bucket)
            {
                for (int square = start; square < end; ++square)
                {
                    assert(result.size() == static_cast<size_t>(PSQTIndex(friendEnemy, piece, bucket, square)));

                    result.push_back({(double)MiddleGamePositionalTables(friendEnemy, bucket, piece, square) + (addPieceValue ? PieceValue[friendEnemy][bucket][piece] : 0),
                                      (double)EndGamePositionalTables(friendEnemy, bucket, piece, square) + (addPieceValue ? PieceValue[friendEnemy][bucket][piece + 5] : 0)});
                }
            }
        };

        for (int friendEnemy = 0; friendEnemy < 2; ++friendEnemy)
        {
            add_piece_values(friendEnemy, 0, 8, 56, true); // Pawns
            for (int piece = 1; piece < 5; ++piece)        // N, B, R, Q
            {
                add_piece_values(friendEnemy, piece, 0, 64, true);
            }
            add_piece_values(friendEnemy, 5, 0, 64, false); // Kings: no PieceValue
        }

        assert(result.size() == psqtIndexCount);

        // DoubledPawnPenalty.add(result);
        KingShieldBonus.add(result);
        KingShieldNonAttackedBonus.add(result);
        BishopPairBonus.add(result);
        BishopCorneredPenalty.add(result);
        BishopCorneredAndBlockedPenalty.add(result);
        BishopInUnblockedLongDiagonalBonus.add(result);
        PieceAttackedByPawnPenalty.add(result);
        PawnKingRingAttacksBonus.add(result);
        KnightKingRingAttacksBonus.add(result);
        KnightOutpostBonus.add(result);
        KnightReachableOutpostBonus.add(result);
        BishopKingRingAttacksBonus.add(result);
        RookKingRingAttacksBonus.add(result);
        QueenKingRingAttacksBonus.add(result);
        PawnPushThreatBonus.add(result);

        // Arrays
        PassedPawnPushBonus.add(result);
        PieceProtectedByPawnBonus.add(result);
        IsolatedPawnPenalty.add(result);
        DoubledPawnPenalty.add(result);
        PawnPhalanxBonus.add(result);
        OpenFileKingPenalty.add(result);
        SemiOpenFileKingPenalty.add(result);
        ConnectedRooksBonus.add(result);
        PawnIslandsBonus.add(result);
        BadBishop_SameColorPawnsPenalty.add(result);
        BadBishop_BlockedCentralPawnsPenalty.add(result);
        SafeCheckBonus.add(result);
        UnsafeCheckBonus.add(result);

        FriendlyKingDistanceToPassedPawnBonus.add(result);
        EnemyKingDistanceToPassedPawnPenalty.add(result);
        BackwardsPawnPenalty.add(result);
        VirtualKingMobilityBonus.add(result);
        KnightMobilityBonus.add(result);
        BishopMobilityBonus.add(result);
        RookMobilityBonus.add(result);
        QueenMobilityBonus.add(result);
        KingMobilityBonus.add(result);
        KnightThreatsBonus.add(result);
        KnightThreatsBonus_Defended.add(result);
        BishopThreatsBonus.add(result);
        BishopThreatsBonus_Defended.add(result);
        RookThreatsBonus.add(result);
        RookThreatsBonus_Defended.add(result);
        QueenThreatsBonus.add(result);
        QueenThreatsBonus_Defended.add(result);
        KingThreatsBonus.add(result);
        KingThreatsBonus_Defended.add(result);

        // Bucketed arrays
        PassedPawnBonus.add(result);
        PassedPawnEnemyBonus.add(result);
        PassedPawnNoEnemiesAheadBonus.add(result);
        PassedPawnNoEnemiesAheadEnemyBonus.add(result);
        OpenFileRookBonus.add(result);
        SemiOpenFileRookBonus.add(result);
        OpenFileRookEnemyBonus.add(result);
        SemiOpenFileRookEnemyBonus.add(result);

        // King danger, always the last ones
        assert(static_cast<int32_t>(result.size()) == king_danger_index());
        KingDangerPawnRingAttack.add(result);
        KingDangerKnightRingAttack.add(result);
        KingDangerBishopRingAttack.add(result);
        KingDangerRookRingAttack.add(result);
        KingDangerQueenRingAttack.add(result);
        KingDangerWeakRingSquare.add(result);
        KingDangerFlankAttack.add(result);
        KingDangerFlankDoubleAttack.add(result);
        KingDangerFlankDefense.add(result);
        KingDangerFlankDoubleDefense.add(result);
        KingDangerNoQueen.add(result);
        KingDangerSafeCheck.add(result);
        KingDangerUnsafeCheck.add(result);

        assert(PassedPawnBonus.bucketTunableSize == 6);
        assert(PassedPawnEnemyBonus.bucketTunableSize == 6);
        assert(PassedPawnNoEnemiesAheadBonus.bucketTunableSize == 6);
        assert(PassedPawnNoEnemiesAheadEnemyBonus.bucketTunableSize == 6);
        assert(OpenFileKingPenalty.bucketTunableSize == 8);
        assert(SemiOpenFileKingPenalty.bucketTunableSize == 8);
        assert(OpenFileRookBonus.bucketTunableSize == 8);
        assert(SemiOpenFileRookBonus.bucketTunableSize == 8);
        assert(OpenFileRookEnemyBonus.bucketTunableSize == 8);
        assert(SemiOpenFileRookEnemyBonus.bucketTunableSize == 8);

        assert(PassedPawnPushBonus.tunableSize == 6);
        assert(PieceProtectedByPawnBonus.tunableSize == 5);
        assert(ConnectedRooksBonus.tunableSize == 8);
        assert(IsolatedPawnPenalty.tunableSize == 8);
        assert(DoubledPawnPenalty.tunableSize == 8);
        assert(PawnPhalanxBonus.tunableSize == 6);
        assert(FriendlyKingDistanceToPassedPawnBonus.tunableSize == 7);
        assert(EnemyKingDistanceToPassedPawnPenalty.tunableSize == 7);
        assert(BackwardsPawnPenalty.tunableSize == 7);
        assert(VirtualKingMobilityBonus.tunableSize == 28);
        assert(KnightMobilityBonus.tunableSize == 9);
        assert(BishopMobilityBonus.tunableSize == 14);
        assert(RookMobilityBonus.tunableSize == 15);
        assert(QueenMobilityBonus.tunableSize == 28);
        assert(KingMobilityBonus.tunableSize == 9);
        assert(KnightThreatsBonus.tunableSize == 6);
        assert(KnightThreatsBonus_Defended.tunableSize == 6);
        assert(BishopThreatsBonus.tunableSize == 6);
        assert(BishopThreatsBonus_Defended.tunableSize == 6);
        assert(RookThreatsBonus.tunableSize == 6);
        assert(RookThreatsBonus_Defended.tunableSize == 6);
        assert(QueenThreatsBonus.tunableSize == 6);
        assert(QueenThreatsBonus_Defended.tunableSize == 6);
        assert(KingThreatsBonus.tunableSize == 6);
        assert(KingThreatsBonus_Defended.tunableSize == 6);

        assert(result.size() == numParameters);

        return result;
    }

    static EvalResult get_fen_eval_result(const std::string &fen)
    {
        chess::Board board;
        board.setFen(fen);
        return get_external_eval_result(board);
    }

    static EvalResult get_external_eval_result(const chess::Board &board);

    static int NormalizeScore(int score);

    static std::array<std::array<tune_t, 12>, PSQTBucketCount> extract_mobility_offset(const parameters_t &parameters, bool isInitial)
    {
        std::array<std::array<tune_t, 12>, PSQTBucketCount> mobilityPieceValues;

        auto knightMobility = KnightMobilityBonus.extract_offset(parameters);
        auto bishopMobility = BishopMobilityBonus.extract_offset(parameters);
        auto rookMobility = RookMobilityBonus.extract_offset(parameters);
        auto queenMobility = QueenMobilityBonus.extract_offset(parameters);

        for (int b = 0; b < PSQTBucketCount; ++b)
        {
            mobilityPieceValues[b].fill(0);

            if (isInitial)
            {
                continue;
            }

            mobilityPieceValues[b][KnightMobilityBonus.pieceIndex] = knightMobility[0];
            mobilityPieceValues[b][KnightMobilityBonus.pieceIndex + 6] = knightMobility[1];

            mobilityPieceValues[b][BishopMobilityBonus.pieceIndex] = bishopMobility[0];
            mobilityPieceValues[b][BishopMobilityBonus.pieceIndex + 6] = bishopMobility[1];

            mobilityPieceValues[b][RookMobilityBonus.pieceIndex] = rookMobility[0];
            mobilityPieceValues[b][RookMobilityBonus.pieceIndex + 6] = rookMobility[1];

            mobilityPieceValues[b][QueenMobilityBonus.pieceIndex] = queenMobility[0];
            mobilityPieceValues[b][QueenMobilityBonus.pieceIndex + 6] = queenMobility[1];
        }

        return mobilityPieceValues;
    }

    static void print_parameters(const parameters_t &parameters, bool isInitial = false, bool isFinal = false)
    {
        auto mobilityPieceValues = extract_mobility_offset(parameters, isInitial);

        print_psqts_cpp(parameters, mobilityPieceValues, true);
        if (isFinal)
        {
            std::cout << "------------------------------------------------------------------------" << std::endl;
        }
        print_cpp_parameters(parameters, mobilityPieceValues, isFinal);
        if (isFinal)
        {
            std::cout << "------------------------------------------------------------------------" << std::endl;
        }

        print_psqts_csharp(parameters, mobilityPieceValues);
        if (isFinal)
        {
            std::cout << "------------------------------------------------------------------------" << std::endl;
        }
        print_csharp_parameters(parameters, mobilityPieceValues, isFinal);
        if (isFinal)
        {
            std::cout << "------------------------------------------------------------------------" << std::endl;
        }
    }

    static void print_step_parameters(const parameters_t &parameters)
    {
        auto mobilityPieceValues = extract_mobility_offset(parameters, false);

        print_psqts_cpp(parameters, mobilityPieceValues, true);
        // print_cpp_parameters(parameters, mobilityPieceValues);
    }

    static void print_csharp_parameters(const parameters_t &parameters, const std::array<std::array<tune_t, 12>, PSQTBucketCount> &mobilityPieceValues, bool isFinal = false)
    {
        std::stringstream ss;
        std::string name;

        // name = NAME(DoubledPawnPenalty);
        // DoubledPawnPenalty.to_json(parameters, ss, name);

        ss << "public static class EvaluationParams" << std::endl
           << "{" << std::endl;

        name = NAME(KingShieldBonus);
        KingShieldBonus.to_csharp(parameters, ss, name);

        name = NAME(KingShieldNonAttackedBonus);
        KingShieldNonAttackedBonus.to_csharp(parameters, ss, name);

        name = NAME(BishopPairBonus);
        BishopPairBonus.to_csharp(parameters, ss, name);

        name = NAME(BishopCorneredPenalty);
        BishopCorneredPenalty.to_csharp(parameters, ss, name);

        name = NAME(BishopCorneredAndBlockedPenalty);
        BishopCorneredAndBlockedPenalty.to_csharp(parameters, ss, name);

        name = NAME(BishopInUnblockedLongDiagonalBonus);
        BishopInUnblockedLongDiagonalBonus.to_csharp(parameters, ss, name);

        name = NAME(PieceAttackedByPawnPenalty);
        PieceAttackedByPawnPenalty.to_csharp(parameters, ss, name);

        name = NAME(PawnKingRingAttacksBonus);
        PawnKingRingAttacksBonus.to_csharp(parameters, ss, name);

        name = NAME(KnightKingRingAttacksBonus);
        KnightKingRingAttacksBonus.to_csharp(parameters, ss, name);

        name = NAME(KnightOutpostBonus);
        KnightOutpostBonus.to_csharp(parameters, ss, name);

        name = NAME(KnightReachableOutpostBonus);
        KnightReachableOutpostBonus.to_csharp(parameters, ss, name);

        name = NAME(BishopKingRingAttacksBonus);
        BishopKingRingAttacksBonus.to_csharp(parameters, ss, name);

        name = NAME(RookKingRingAttacksBonus);
        RookKingRingAttacksBonus.to_csharp(parameters, ss, name);

        name = NAME(QueenKingRingAttacksBonus);
        QueenKingRingAttacksBonus.to_csharp(parameters, ss, name);

        name = NAME(PawnPushThreatBonus);
        PawnPushThreatBonus.to_csharp(parameters, ss, name);

        // Arrays
        name = NAME(PassedPawnPushBonus);
        PassedPawnPushBonus.to_csharp(parameters, ss, name);

        name = NAME(PieceProtectedByPawnBonus);
        PieceProtectedByPawnBonus.to_csharp(parameters, ss, name);

        name = NAME(IsolatedPawnPenalty);
        IsolatedPawnPenalty.to_csharp(parameters, ss, name);

        name = NAME(DoubledPawnPenalty);
        DoubledPawnPenalty.to_csharp(parameters, ss, name);

        name = NAME(PawnPhalanxBonus);
        PawnPhalanxBonus.to_csharp(parameters, ss, name);

        name = NAME(ConnectedRooksBonus);
        ConnectedRooksBonus.to_csharp(parameters, ss, name);

        name = NAME(PawnIslandsBonus);
        PawnIslandsBonus.to_csharp(parameters, ss, name);

        name = NAME(BadBishop_SameColorPawnsPenalty);
        BadBishop_SameColorPawnsPenalty.to_csharp(parameters, ss, name);

        name = NAME(BadBishop_BlockedCentralPawnsPenalty);
        BadBishop_BlockedCentralPawnsPenalty.to_csharp(parameters, ss, name);

        name = NAME(SafeCheckBonus);
        SafeCheckBonus.to_csharp(parameters, ss, name);

        name = NAME(UnsafeCheckBonus);
        UnsafeCheckBonus.to_csharp(parameters, ss, name);

        name = NAME(FriendlyKingDistanceToPassedPawnBonus);
        FriendlyKingDistanceToPassedPawnBonus.to_csharp(parameters, ss, name);

        name = NAME(EnemyKingDistanceToPassedPawnPenalty);
        EnemyKingDistanceToPassedPawnPenalty.to_csharp(parameters, ss, name);

        name = NAME(BackwardsPawnPenalty);
        BackwardsPawnPenalty.to_csharp(parameters, ss, name);

        name = NAME(VirtualKingMobilityBonus);
        VirtualKingMobilityBonus.to_csharp(parameters, ss, name);

        name = NAME(KnightMobilityBonus);
        KnightMobilityBonus.to_csharp(parameters, ss, name, mobilityPieceValues);

        name = NAME(BishopMobilityBonus);
        BishopMobilityBonus.to_csharp(parameters, ss, name, mobilityPieceValues);

        name = NAME(RookMobilityBonus);
        RookMobilityBonus.to_csharp(parameters, ss, name, mobilityPieceValues);

        name = NAME(QueenMobilityBonus);
        QueenMobilityBonus.to_csharp(parameters, ss, name, mobilityPieceValues);

        name = NAME(KingMobilityBonus);
        KingMobilityBonus.to_csharp(parameters, ss, name, mobilityPieceValues);

        name = NAME(KnightThreatsBonus);
        KnightThreatsBonus.to_csharp(parameters, ss, name);

        name = NAME(KnightThreatsBonus_Defended);
        KnightThreatsBonus_Defended.to_csharp(parameters, ss, name);

        name = NAME(BishopThreatsBonus);
        BishopThreatsBonus.to_csharp(parameters, ss, name);

        name = NAME(BishopThreatsBonus_Defended);
        BishopThreatsBonus_Defended.to_csharp(parameters, ss, name);

        name = NAME(RookThreatsBonus);
        RookThreatsBonus.to_csharp(parameters, ss, name);

        name = NAME(RookThreatsBonus_Defended);
        RookThreatsBonus_Defended.to_csharp(parameters, ss, name);

        name = NAME(QueenThreatsBonus);
        QueenThreatsBonus.to_csharp(parameters, ss, name);

        name = NAME(QueenThreatsBonus_Defended);
        QueenThreatsBonus_Defended.to_csharp(parameters, ss, name);

        name = NAME(KingThreatsBonus);
        KingThreatsBonus.to_csharp(parameters, ss, name);

        name = NAME(KingThreatsBonus_Defended);
        KingThreatsBonus_Defended.to_csharp(parameters, ss, name);

        // Bucketed arrays
        name = NAME(PassedPawnBonus);
        PassedPawnBonus.to_csharp(parameters, ss, name);

        name = NAME(PassedPawnEnemyBonus);
        PassedPawnEnemyBonus.to_csharp(parameters, ss, name);

        name = NAME(PassedPawnNoEnemiesAheadBonus);
        PassedPawnNoEnemiesAheadBonus.to_csharp(parameters, ss, name);

        name = NAME(PassedPawnNoEnemiesAheadEnemyBonus);
        PassedPawnNoEnemiesAheadEnemyBonus.to_csharp(parameters, ss, name);

        name = NAME(OpenFileKingPenalty);
        OpenFileKingPenalty.to_csharp(parameters, ss, name);

        name = NAME(SemiOpenFileKingPenalty);
        SemiOpenFileKingPenalty.to_csharp(parameters, ss, name);

        name = NAME(OpenFileRookBonus);
        OpenFileRookBonus.to_csharp(parameters, ss, name);

        name = NAME(SemiOpenFileRookBonus);
        SemiOpenFileRookBonus.to_csharp(parameters, ss, name);

        name = NAME(OpenFileRookEnemyBonus);
        OpenFileRookEnemyBonus.to_csharp(parameters, ss, name);

        name = NAME(SemiOpenFileRookEnemyBonus);
        SemiOpenFileRookEnemyBonus.to_csharp(parameters, ss, name);

        // King danger
        name = NAME(KingDangerPawnRingAttack);
        KingDangerPawnRingAttack.to_csharp(parameters, ss, name);

        name = NAME(KingDangerKnightRingAttack);
        KingDangerKnightRingAttack.to_csharp(parameters, ss, name);

        name = NAME(KingDangerBishopRingAttack);
        KingDangerBishopRingAttack.to_csharp(parameters, ss, name);

        name = NAME(KingDangerRookRingAttack);
        KingDangerRookRingAttack.to_csharp(parameters, ss, name);

        name = NAME(KingDangerQueenRingAttack);
        KingDangerQueenRingAttack.to_csharp(parameters, ss, name);

        name = NAME(KingDangerWeakRingSquare);
        KingDangerWeakRingSquare.to_csharp(parameters, ss, name);

        name = NAME(KingDangerFlankAttack);
        KingDangerFlankAttack.to_csharp(parameters, ss, name);

        name = NAME(KingDangerFlankDoubleAttack);
        KingDangerFlankDoubleAttack.to_csharp(parameters, ss, name);

        name = NAME(KingDangerFlankDefense);
        KingDangerFlankDefense.to_csharp(parameters, ss, name);

        name = NAME(KingDangerFlankDoubleDefense);
        KingDangerFlankDoubleDefense.to_csharp(parameters, ss, name);

        name = NAME(KingDangerNoQueen);
        KingDangerNoQueen.to_csharp(parameters, ss, name);

        name = NAME(KingDangerSafeCheck);
        KingDangerSafeCheck.to_csharp(parameters, ss, name);

        name = NAME(KingDangerUnsafeCheck);
        KingDangerUnsafeCheck.to_csharp(parameters, ss, name);

        if (isFinal)
        {
            std::cout << ss.str() << std::endl;
        }

        std::string filename = "TunableEvalParameters-" + std::to_string(print_counter) + ".cs";
        std::ofstream file(filename, std::ofstream::out | std::ofstream::app | std::ofstream::ate);

        if (file.is_open())
        {
            file << ss.rdbuf();

            file << "}\n"
                 << std::endl
                 << "#pragma warning restore IDE0055, IDE1006, RCS1036, MA0007 // Discard formatting and naming styles\n";
        }
        file.close();
    }

    static void print_cpp_parameters(const parameters_t &parameters, const std::array<std::array<tune_t, 12>, PSQTBucketCount> &mobilityPieceValues, bool isFinal = false)
    {
        std::stringstream ss;
        std::string name;

        // name = NAME(DoubledPawnPenalty);
        // DoubledPawnPenalty.to_json(parameters, ss, name);

        name = NAME(KingShieldBonus);
        KingShieldBonus.to_cpp(parameters, ss, name);

        name = NAME(KingShieldNonAttackedBonus);
        KingShieldNonAttackedBonus.to_cpp(parameters, ss, name);

        name = NAME(BishopPairBonus);
        BishopPairBonus.to_cpp(parameters, ss, name);

        name = NAME(BishopCorneredPenalty);
        BishopCorneredPenalty.to_cpp(parameters, ss, name);

        name = NAME(BishopCorneredAndBlockedPenalty);
        BishopCorneredAndBlockedPenalty.to_cpp(parameters, ss, name);

        name = NAME(BishopInUnblockedLongDiagonalBonus);
        BishopInUnblockedLongDiagonalBonus.to_cpp(parameters, ss, name);

        name = NAME(PieceAttackedByPawnPenalty);
        PieceAttackedByPawnPenalty.to_cpp(parameters, ss, name);

        name = NAME(PawnKingRingAttacksBonus);
        PawnKingRingAttacksBonus.to_cpp(parameters, ss, name);

        name = NAME(KnightKingRingAttacksBonus);
        KnightKingRingAttacksBonus.to_cpp(parameters, ss, name);

        name = NAME(KnightOutpostBonus);
        KnightOutpostBonus.to_cpp(parameters, ss, name);

        name = NAME(KnightReachableOutpostBonus);
        KnightReachableOutpostBonus.to_cpp(parameters, ss, name);

        name = NAME(BishopKingRingAttacksBonus);
        BishopKingRingAttacksBonus.to_cpp(parameters, ss, name);

        name = NAME(RookKingRingAttacksBonus);
        RookKingRingAttacksBonus.to_cpp(parameters, ss, name);

        name = NAME(QueenKingRingAttacksBonus);
        QueenKingRingAttacksBonus.to_cpp(parameters, ss, name);

        name = NAME(PawnPushThreatBonus);
        PawnPushThreatBonus.to_cpp(parameters, ss, name);

        // Arrays
        name = NAME(PassedPawnPushBonus);
        PassedPawnPushBonus.to_cpp(parameters, ss, name);

        name = NAME(PieceProtectedByPawnBonus);
        PieceProtectedByPawnBonus.to_cpp(parameters, ss, name);
        ss << "\n";

        name = NAME(IsolatedPawnPenalty);
        IsolatedPawnPenalty.to_cpp(parameters, ss, name);
        ss << "\n";

        name = NAME(DoubledPawnPenalty);
        DoubledPawnPenalty.to_cpp(parameters, ss, name);
        ss << "\n";

        name = NAME(PawnPhalanxBonus);
        PawnPhalanxBonus.to_cpp(parameters, ss, name);
        ss << "\n";

        name = NAME(ConnectedRooksBonus);
        ConnectedRooksBonus.to_cpp(parameters, ss, name);
        ss << "\n";

        name = NAME(PawnIslandsBonus);
        PawnIslandsBonus.to_cpp(parameters, ss, name);
        ss << "\n";

        name = NAME(BadBishop_SameColorPawnsPenalty);
        BadBishop_SameColorPawnsPenalty.to_cpp(parameters, ss, name);
        ss << "\n";

        name = NAME(BadBishop_BlockedCentralPawnsPenalty);
        BadBishop_BlockedCentralPawnsPenalty.to_cpp(parameters, ss, name);
        ss << "\n";

        name = NAME(SafeCheckBonus);
        SafeCheckBonus.to_cpp(parameters, ss, name);
        ss << "\n";

        name = NAME(UnsafeCheckBonus);
        UnsafeCheckBonus.to_cpp(parameters, ss, name);
        ss << "\n";

        name = NAME(FriendlyKingDistanceToPassedPawnBonus);
        FriendlyKingDistanceToPassedPawnBonus.to_cpp(parameters, ss, name);

        name = NAME(EnemyKingDistanceToPassedPawnPenalty);
        EnemyKingDistanceToPassedPawnPenalty.to_cpp(parameters, ss, name);

        name = NAME(BackwardsPawnPenalty);
        BackwardsPawnPenalty.to_cpp(parameters, ss, name);

        name = NAME(VirtualKingMobilityBonus);
        VirtualKingMobilityBonus.to_cpp(parameters, ss, name);

        name = NAME(KnightMobilityBonus);
        KnightMobilityBonus.to_cpp(parameters, ss, name, mobilityPieceValues);

        name = NAME(BishopMobilityBonus);
        BishopMobilityBonus.to_cpp(parameters, ss, name, mobilityPieceValues);

        name = NAME(RookMobilityBonus);
        RookMobilityBonus.to_cpp(parameters, ss, name, mobilityPieceValues);

        name = NAME(QueenMobilityBonus);
        QueenMobilityBonus.to_cpp(parameters, ss, name, mobilityPieceValues);

        name = NAME(KingMobilityBonus);
        KingMobilityBonus.to_cpp(parameters, ss, name, mobilityPieceValues);

        name = NAME(KnightThreatsBonus);
        KnightThreatsBonus.to_cpp(parameters, ss, name);

        name = NAME(KnightThreatsBonus_Defended);
        KnightThreatsBonus_Defended.to_cpp(parameters, ss, name);

        name = NAME(BishopThreatsBonus);
        BishopThreatsBonus.to_cpp(parameters, ss, name);

        name = NAME(BishopThreatsBonus_Defended);
        BishopThreatsBonus_Defended.to_cpp(parameters, ss, name);

        name = NAME(RookThreatsBonus);
        RookThreatsBonus.to_cpp(parameters, ss, name);

        name = NAME(RookThreatsBonus_Defended);
        RookThreatsBonus_Defended.to_cpp(parameters, ss, name);

        name = NAME(QueenThreatsBonus);
        QueenThreatsBonus.to_cpp(parameters, ss, name);

        name = NAME(QueenThreatsBonus_Defended);
        QueenThreatsBonus_Defended.to_cpp(parameters, ss, name);

        name = NAME(KingThreatsBonus);
        KingThreatsBonus.to_cpp(parameters, ss, name);

        name = NAME(KingThreatsBonus_Defended);
        KingThreatsBonus_Defended.to_cpp(parameters, ss, name);

        // Bucketed arrays
        name = NAME(PassedPawnBonus);
        PassedPawnBonus.to_cpp(parameters, ss, name);

        name = NAME(PassedPawnEnemyBonus);
        PassedPawnEnemyBonus.to_cpp(parameters, ss, name);

        name = NAME(PassedPawnNoEnemiesAheadBonus);
        PassedPawnNoEnemiesAheadBonus.to_cpp(parameters, ss, name);

        name = NAME(PassedPawnNoEnemiesAheadEnemyBonus);
        PassedPawnNoEnemiesAheadEnemyBonus.to_cpp(parameters, ss, name);

        name = NAME(OpenFileKingPenalty);
        OpenFileKingPenalty.to_cpp(parameters, ss, name);

        name = NAME(SemiOpenFileKingPenalty);
        SemiOpenFileKingPenalty.to_cpp(parameters, ss, name);

        name = NAME(OpenFileRookBonus);
        OpenFileRookBonus.to_cpp(parameters, ss, name);

        name = NAME(SemiOpenFileRookBonus);
        SemiOpenFileRookBonus.to_cpp(parameters, ss, name);

        name = NAME(OpenFileRookEnemyBonus);
        OpenFileRookEnemyBonus.to_cpp(parameters, ss, name);

        name = NAME(SemiOpenFileRookEnemyBonus);
        SemiOpenFileRookEnemyBonus.to_cpp(parameters, ss, name);

        // King danger
        name = NAME(KingDangerPawnRingAttack);
        KingDangerPawnRingAttack.to_cpp(parameters, ss, name);

        name = NAME(KingDangerKnightRingAttack);
        KingDangerKnightRingAttack.to_cpp(parameters, ss, name);

        name = NAME(KingDangerBishopRingAttack);
        KingDangerBishopRingAttack.to_cpp(parameters, ss, name);

        name = NAME(KingDangerRookRingAttack);
        KingDangerRookRingAttack.to_cpp(parameters, ss, name);

        name = NAME(KingDangerQueenRingAttack);
        KingDangerQueenRingAttack.to_cpp(parameters, ss, name);

        name = NAME(KingDangerWeakRingSquare);
        KingDangerWeakRingSquare.to_cpp(parameters, ss, name);

        name = NAME(KingDangerFlankAttack);
        KingDangerFlankAttack.to_cpp(parameters, ss, name);

        name = NAME(KingDangerFlankDoubleAttack);
        KingDangerFlankDoubleAttack.to_cpp(parameters, ss, name);

        name = NAME(KingDangerFlankDefense);
        KingDangerFlankDefense.to_cpp(parameters, ss, name);

        name = NAME(KingDangerFlankDoubleDefense);
        KingDangerFlankDoubleDefense.to_cpp(parameters, ss, name);

        name = NAME(KingDangerNoQueen);
        KingDangerNoQueen.to_cpp(parameters, ss, name);

        name = NAME(KingDangerSafeCheck);
        KingDangerSafeCheck.to_cpp(parameters, ss, name);

        name = NAME(KingDangerUnsafeCheck);
        KingDangerUnsafeCheck.to_cpp(parameters, ss, name);

        if (isFinal)
        {
            std::cout << ss.str() << std::endl;
        }

        std::string filename = "tunable_eval_terms-" + std::to_string(print_counter) + ".cpp";
        std::ofstream file(filename, std::ofstream::out | std::ofstream::app | std::ofstream::ate);

        if (file.is_open())
        {
            file << ss.rdbuf();
        }
        file.close();
    }
};

static inline parameters_t initialParameters = Lynx::get_initial_parameters();

inline bool LinearPackedScoreMatches(const std::vector<std::int16_t> &coefficients, int32_t packedScore)
{
    tune_t mg = 0, eg = 0;
    for_each_coefficient(coefficients, [&](const size_t index, const int16_t coefficient)
    {
        mg += coefficient * initialParameters[index][0];
        eg += coefficient * initialParameters[index][1];
    });

    // All the initial parameters are integers, so the sums are exact
    if (mg == UnpackMG(packedScore) && eg == UnpackEG(packedScore))
    {
        return true;
    }

    std::ostringstream ss;
    ss << "Linear model vs packed score mismatch: mg " << mg << " vs " << UnpackMG(packedScore)
       << ", eg " << eg << " vs " << UnpackEG(packedScore) << "\n";
    std::cerr << ss.str();

    return false;
}

void IncrementCoefficients(coefficients_t &coefficients, int index, const chess::Color &color, int increment = 1)
{
    coefficients[index] += color == chess::Color::WHITE
                               ? increment
                               : -increment;
}

struct KingDanger
{
    std::array<int, 2> danger{};
    std::array<coefficients_t, 2> coefficients{coefficients_t(numKingDangerParameters), coefficients_t(numKingDangerParameters)};

    void Increase(const chess::Color &attackingSide, const TunableKingDanger &weight, int count, int weightIndex = 0)
    {
        const auto side = static_cast<int>(attackingSide);

        danger[side] += weight.value(weightIndex) * count;
        coefficients[side][weight.coefficient_index(weightIndex) - Lynx::king_danger_index()] += count;
    }

    static int AdjustKingDanger(int danger)
    {
        danger = std::min(danger, maxKingDanger);

        return (danger * (128 + std::max(danger, 0))) >> 10;
    }

    int Score() const { return AdjustKingDanger(danger[0]) - AdjustKingDanger(danger[1]); }
};

chess::U64 GetPieceSwappingEndianness(const chess::Board &board, const chess::PieceType &piece, const chess::Color &color)
{
    return __builtin_bswap64(board.pieces(piece, color).getBits());
}

void ResetLS1B(std::uint64_t &board)
{
    board &= (board - 1);
}

int PawnAdditionalEvaluation(int squareIndex, int bucket, int oppositeSideBucket, int sameSideKingSquare, int oppositeSideKingSquare, const std::array<u64, 12> &attacks, const chess::Board &board, const chess::Color &color, coefficients_t &coefficients)
{
    int packedBonus = 0;
    // auto doublePawnsCount = chess::builtin::popcount(GetPieceSwappingEndianness(board, chess::PieceType::PAWN, color) & (FileMasks[squareIndex]));
    // if (doublePawnsCount > 1)
    // {
    //     packedBonus += doublePawnsCount * DoubledPawnPenalty_Packed;
    //     IncrementCoefficients(coefficients, DoubledPawnPenalty_Index, color);
    // }

    const auto whitePawns = GetPieceSwappingEndianness(board, chess::PieceType::PAWN, chess::Color::WHITE);
    const auto blackPawns = GetPieceSwappingEndianness(board, chess::PieceType::PAWN, chess::Color::BLACK);
    const auto whitePieces = __builtin_bswap64(board.us(chess::Color::WHITE).getBits());
    const auto blackPieces = __builtin_bswap64(board.us(chess::Color::BLACK).getBits());

    auto pieceIndex = 0;
    auto sameSidePawns = whitePawns;
    auto oppositeSidePawns = blackPawns;
    auto oppositeSidePieces = blackPieces;
    auto passedPawnMask = WhitePassedPawnMasks[squareIndex];
    auto rank = Rank[squareIndex];
    auto pushSquare = squareIndex - 8;

    if (color == chess::Color::BLACK)
    {
        pieceIndex = 6;
        sameSidePawns = blackPawns;
        oppositeSidePawns = whitePawns;
        oppositeSidePieces = whitePieces;
        passedPawnMask = BlackPassedPawnMasks[squareIndex];
        rank = 7 - rank;
        pushSquare = squareIndex + 8;
    }

    // Isolated pawn
    if ((sameSidePawns & IsolatedPawnMasks[squareIndex]) == 0) // isIsolatedPawn
    {
        const auto file = File[squareIndex];
        packedBonus += IsolatedPawnPenalty.packed[file];
        IncrementCoefficients(coefficients, IsolatedPawnPenalty.index - IsolatedPawnPenalty.start + file, color);
    }
    // Backwards pawn
    else if (!GetBit(attacks[pieceIndex], squareIndex) &&
             (GetBit(oppositeSidePawns, pushSquare) ||      // Blocked
              GetBit(attacks[6 - pieceIndex], pushSquare))) // Push square attacked by opponent pawns
    {
        packedBonus += BackwardsPawnPenalty.packed[rank];
        IncrementCoefficients(coefficients, BackwardsPawnPenalty.index - BackwardsPawnPenalty.start + rank, color);
    }

    // Passed pawn
    if ((oppositeSidePawns & passedPawnMask) == 0)
    {
        packedBonus += PassedPawnBonus.packed(bucket, rank);
        IncrementCoefficients(coefficients, PassedPawnBonus.index(bucket, rank - PassedPawnBonus.start), color); // There's no coefficient for rank 0

        packedBonus += PassedPawnEnemyBonus.packed(oppositeSideBucket, rank);
        IncrementCoefficients(coefficients, PassedPawnEnemyBonus.index(oppositeSideBucket, rank - PassedPawnEnemyBonus.start), color); // There's no coefficient for rank 0

        // Passed pawn without opponent pieces ahead (in its passed pawn mask)
        if ((oppositeSidePieces & passedPawnMask) == 0)
        {
            packedBonus += PassedPawnNoEnemiesAheadBonus.packed(bucket, rank);
            IncrementCoefficients(coefficients, PassedPawnNoEnemiesAheadBonus.index(bucket, rank - PassedPawnNoEnemiesAheadBonus.start), color); // There's no coefficient for rank 0

            packedBonus += PassedPawnNoEnemiesAheadEnemyBonus.packed(oppositeSideBucket, rank);
            IncrementCoefficients(coefficients, PassedPawnNoEnemiesAheadEnemyBonus.index(oppositeSideBucket, rank - PassedPawnNoEnemiesAheadEnemyBonus.start), color); // There's no coefficient for rank 0
        }

        // King distance to passed pawn
        const auto friendlyKingDistance = ChebyshevDistance(sameSideKingSquare, squareIndex);
        packedBonus += FriendlyKingDistanceToPassedPawnBonus.packed[friendlyKingDistance];
        IncrementCoefficients(coefficients, FriendlyKingDistanceToPassedPawnBonus.index + friendlyKingDistance - FriendlyKingDistanceToPassedPawnBonus.start, color);

        // Enemy king distance to passed pawn
        const auto enemyKingDistance = ChebyshevDistance(oppositeSideKingSquare, squareIndex);
        packedBonus += EnemyKingDistanceToPassedPawnPenalty.packed[enemyKingDistance];
        IncrementCoefficients(coefficients, EnemyKingDistanceToPassedPawnPenalty.index + enemyKingDistance - EnemyKingDistanceToPassedPawnPenalty.start, color);
    }

    // Pawn phalanx
    if (File[squareIndex] != 7 && GetBit(sameSidePawns, squareIndex + 1))
    {
        packedBonus += PawnPhalanxBonus.packed[rank];
        IncrementCoefficients(coefficients, PawnPhalanxBonus.index + rank - PawnPhalanxBonus.start, color);
    }

    return packedBonus;
}

int RookAdditionalEvaluation(int squareIndex, int bucket, int oppositeSideBucket, const u64 opponentPawnAttacks, int oppositeSideKingSquare, const chess::Board &board, const chess::Color &color, coefficients_t &coefficients, KingDanger &kingDanger)
{
    const auto occupancy = __builtin_bswap64(board.occ().getBits());
    const auto attacks = chess::attacks::rook(static_cast<chess::Square>(squareIndex), occupancy).getBits();
    const auto sameSidePawns = GetPieceSwappingEndianness(board, chess::PieceType::PAWN, color);

    // Mobility
    const auto squaresToExcludeFromMobility = (~sameSidePawns) & (~opponentPawnAttacks);
    const auto mobilityCount = chess::builtin::popcount(attacks & squaresToExcludeFromMobility);
    int packedBonus = RookMobilityBonus.packed[mobilityCount];
    IncrementCoefficients(coefficients, RookMobilityBonus.index + mobilityCount, color);

    // King ring attacks
    const auto kingRing = KingRing[oppositeSideKingSquare];
    const auto kingRingAttacksCount = chess::builtin::popcount(attacks & kingRing);
    packedBonus += RookKingRingAttacksBonus.packed * kingRingAttacksCount;
    IncrementCoefficients(coefficients, RookKingRingAttacksBonus.index, color, kingRingAttacksCount);

    kingDanger.Increase(color, KingDangerRookRingAttack, kingRingAttacksCount);

    // Open file
    if (((GetPieceSwappingEndianness(board, chess::PieceType::PAWN, chess::Color::WHITE) | GetPieceSwappingEndianness(board, chess::PieceType::PAWN, chess::Color::BLACK)) & FileMasks[squareIndex]) == 0)
    {
        const auto file = File[squareIndex];

        packedBonus += OpenFileRookBonus.packed(bucket, file);
        IncrementCoefficients(coefficients, OpenFileRookBonus.index(bucket, file), color);

        packedBonus += OpenFileRookEnemyBonus.packed(oppositeSideBucket, file);
        IncrementCoefficients(coefficients, OpenFileRookEnemyBonus.index(oppositeSideBucket, file), color);
    }
    else
    {
        // Semi-open file
        if ((GetPieceSwappingEndianness(board, chess::PieceType::PAWN, color) & FileMasks[squareIndex]) == 0)
        {
            const auto file = File[squareIndex];

            packedBonus += SemiOpenFileRookBonus.packed(bucket, file);
            IncrementCoefficients(coefficients, SemiOpenFileRookBonus.index(bucket, file), color);

            packedBonus += SemiOpenFileRookEnemyBonus.packed(oppositeSideBucket, file);
            IncrementCoefficients(coefficients, SemiOpenFileRookEnemyBonus.index(oppositeSideBucket, file), color);
        }
    }

    // Connected rooks
    if (chess::builtin::popcount(attacks & GetPieceSwappingEndianness(board, chess::PieceType::ROOK, color)) >= 1)
    {
        auto rank = Rank[squareIndex];
        if (color == chess::Color::BLACK)
        {
            rank = 7 - rank;
        }

        packedBonus += ConnectedRooksBonus.packed[rank];
        IncrementCoefficients(coefficients, ConnectedRooksBonus.index - ConnectedRooksBonus.start + rank, color);
    }

    return packedBonus;
}

int KnightAdditionalEvaluation(int squareIndex, const u64 opponentPawnAttacks, int oppositeSideKingSquare, const chess::Board &board, const chess::Color &color, coefficients_t &coefficients, KingDanger &kingDanger)
{
    const auto attacks = chess::attacks::knight(static_cast<chess::Square>(squareIndex)).getBits();
    const auto sameSidePawns = GetPieceSwappingEndianness(board, chess::PieceType::PAWN, color);

    // Mobility
    const auto squaresToExcludeFromMobility = (~sameSidePawns) & (~opponentPawnAttacks);
    const auto mobilityCount = chess::builtin::popcount(attacks & squaresToExcludeFromMobility);
    auto packedBonus = KnightMobilityBonus.packed[mobilityCount];
    IncrementCoefficients(coefficients, KnightMobilityBonus.index + mobilityCount, color);

    // King ring attacks
    const auto kingRing = KingRing[oppositeSideKingSquare];
    const auto kingRingAttacksCount = chess::builtin::popcount(attacks & kingRing);
    packedBonus += KnightKingRingAttacksBonus.packed * kingRingAttacksCount;
    IncrementCoefficients(coefficients, KnightKingRingAttacksBonus.index, color, kingRingAttacksCount);

    kingDanger.Increase(color, KingDangerKnightRingAttack, kingRingAttacksCount);

    // Outposts: central ranks squares, protected by our pawns and that can't ever be attacked by enemy pawns
    const auto isWhite = color == chess::Color::WHITE;

    const auto outpostRanks =
        isWhite
            ? WhiteOutpostRanks
            : BlackOutpostRanks;

    const auto currentAndPotentialEnemyPawnAttacks =
        isWhite
            ? FillDown(opponentPawnAttacks)
            : FillUp(opponentPawnAttacks);

    const auto outposts = outpostRanks & PawnAttacks(sameSidePawns, color) & ~currentAndPotentialEnemyPawnAttacks;
    const auto sameSidePieces = __builtin_bswap64(board.us(color).getBits());

    if (GetBit(outposts, squareIndex))
    {
        packedBonus += KnightOutpostBonus.packed;
        IncrementCoefficients(coefficients, KnightOutpostBonus.index, color);
    }
    else if ((attacks & outposts & ~sameSidePieces) != 0)
    {
        packedBonus += KnightReachableOutpostBonus.packed;
        IncrementCoefficients(coefficients, KnightReachableOutpostBonus.index, color);
    }

    return packedBonus;
}

int BishopAdditionalEvaluation(int squareIndex, int pieceIndex, const u64 opponentPawnAttacks, int oppositeSideKingSquare, const chess::Board &board, const chess::Color &color, coefficients_t &coefficients, KingDanger &kingDanger)
{
    const auto occupancy = __builtin_bswap64(board.occ().getBits());
    const auto attacks = chess::attacks::bishop(static_cast<chess::Square>(squareIndex), occupancy).getBits();
    const auto sameSidePawns = GetPieceSwappingEndianness(board, chess::PieceType::PAWN, color);

    // Mobility
    const auto squaresToExcludeFromMobility = (~sameSidePawns) & (~opponentPawnAttacks);
    const auto mobilityCount = chess::builtin::popcount(attacks & squaresToExcludeFromMobility);
    auto packedBonus = BishopMobilityBonus.packed[mobilityCount];
    IncrementCoefficients(coefficients, BishopMobilityBonus.index + mobilityCount, color);

    // King ring attacks
    const auto kingRing = KingRing[oppositeSideKingSquare];
    const auto kingRingAttacksCount = chess::builtin::popcount(attacks & kingRing);
    packedBonus += BishopKingRingAttacksBonus.packed * kingRingAttacksCount;
    IncrementCoefficients(coefficients, BishopKingRingAttacksBonus.index, color, kingRingAttacksCount);

    kingDanger.Increase(color, KingDangerBishopRingAttack, kingRingAttacksCount);

    // Bad bishop - same color pawns
    const auto sameColorPawnsCount = chess::builtin::popcount(sameSidePawns &
                                                              (DarkSquares[squareIndex] == 1
                                                                   ? DarkSquaresBitBoard
                                                                   : LightSquaresBitBoard));

    packedBonus += BadBishop_SameColorPawnsPenalty.packed[sameColorPawnsCount];
    IncrementCoefficients(coefficients, BadBishop_SameColorPawnsPenalty.index + sameColorPawnsCount, color);

    // Blocked central pawns
    const auto sameSideCentralPawns = sameSidePawns & CentralFiles;
    const auto pawnBlockerSquares = pieceIndex == static_cast<int>(chess::Piece::WHITEBISHOP)
                                        ? ShiftUp(sameSideCentralPawns)
                                        : ShiftDown(sameSideCentralPawns);

    const auto pawnBlockers = pawnBlockerSquares & __builtin_bswap64(board.them(color).getBits());
    const auto pawnBlockersCount = chess::builtin::popcount(pawnBlockers);

    packedBonus += BadBishop_BlockedCentralPawnsPenalty.packed[pawnBlockersCount];
    IncrementCoefficients(coefficients, BadBishop_BlockedCentralPawnsPenalty.index - BadBishop_BlockedCentralPawnsPenalty.start + pawnBlockersCount, color);

    // Bishop in unblocked long diagonals
    if (chess::builtin::popcount(attacks & CentralSquares) == 2)
    {
        packedBonus += BishopInUnblockedLongDiagonalBonus.packed;
        IncrementCoefficients(coefficients, BishopInUnblockedLongDiagonalBonus.index, color);
    }

    if (!GetBit(Corners, squareIndex))
    {
        return packedBonus;
    }

    // Cornered/trapped bishop
    if (color == chess::Color::WHITE)
    {
        const int a1 = 56, h1 = 63, b2 = 49, g2 = 54;

        if (squareIndex == a1 && board.at(b2 ^ 56) == chess::Piece::WHITEPAWN)
        {
            const auto squareInFrontOfPawn = b2 - 8;

            if (board.at(squareInFrontOfPawn ^ 56) == chess::Piece::NONE)
            {
                packedBonus += BishopCorneredPenalty.packed;
                IncrementCoefficients(coefficients, BishopCorneredPenalty.index, color);
            }
            else
            {
                packedBonus += BishopCorneredAndBlockedPenalty.packed;
                IncrementCoefficients(coefficients, BishopCorneredAndBlockedPenalty.index, color);
            }
        }
        else if (squareIndex == h1 && board.at(g2 ^ 56) == chess::Piece::WHITEPAWN)
        {
            const auto squareInFrontOfPawn = g2 - 8;

            if (board.at(squareInFrontOfPawn ^ 56) == chess::Piece::NONE)
            {
                packedBonus += BishopCorneredPenalty.packed;
                IncrementCoefficients(coefficients, BishopCorneredPenalty.index, color);
            }
            else
            {
                packedBonus += BishopCorneredAndBlockedPenalty.packed;
                IncrementCoefficients(coefficients, BishopCorneredAndBlockedPenalty.index, color);
            }
        }
    }
    else
    {
        const int a8 = 0, h8 = 7, b7 = 9, g7 = 14;

        if (squareIndex == a8 && board.at(b7 ^ 56) == chess::Piece::BLACKPAWN)
        {
            const auto squareInFrontOfPawn = b7 + 8;

            if (board.at(squareInFrontOfPawn ^ 56) == chess::Piece::NONE)
            {
                packedBonus += BishopCorneredPenalty.packed;
                IncrementCoefficients(coefficients, BishopCorneredPenalty.index, color);
            }
            else
            {
                packedBonus += BishopCorneredAndBlockedPenalty.packed;
                IncrementCoefficients(coefficients, BishopCorneredAndBlockedPenalty.index, color);
            }
        }
        else if (squareIndex == h8 && board.at(g7 ^ 56) == chess::Piece::BLACKPAWN)
        {
            const auto squareInFrontOfPawn = g7 + 8;
            if (board.at(squareInFrontOfPawn ^ 56) == chess::Piece::NONE)
            {
                packedBonus += BishopCorneredPenalty.packed;
                IncrementCoefficients(coefficients, BishopCorneredPenalty.index, color);
            }
            else
            {
                packedBonus += BishopCorneredAndBlockedPenalty.packed;
                IncrementCoefficients(coefficients, BishopCorneredAndBlockedPenalty.index, color);
            }
        }
    }

    return packedBonus;
}

int QueenAdditionalEvaluation(int squareIndex, const u64 opponentPawnAttacks, int oppositeSideKingSquare, const chess::Board &board, const chess::Color &color, coefficients_t &coefficients, KingDanger &kingDanger)
{
    const auto occupancy = __builtin_bswap64(board.occ().getBits());
    const auto attacks = chess::attacks::queen(static_cast<chess::Square>(squareIndex), occupancy).getBits();
    const auto sameSidePawns = GetPieceSwappingEndianness(board, chess::PieceType::PAWN, color);

    // Mobility
    const auto squaresToExcludeFromMobility = (~sameSidePawns) & (~opponentPawnAttacks);
    const auto mobilityCount = chess::builtin::popcount(attacks & squaresToExcludeFromMobility);
    auto packedBonus = QueenMobilityBonus.packed[mobilityCount];
    IncrementCoefficients(coefficients, QueenMobilityBonus.index + mobilityCount, color);

    // King ring attacks
    const auto kingRing = KingRing[oppositeSideKingSquare];
    const auto kingRingAttacksCount = chess::builtin::popcount(attacks & kingRing);
    packedBonus += QueenKingRingAttacksBonus.packed * kingRingAttacksCount;
    IncrementCoefficients(coefficients, QueenKingRingAttacksBonus.index, color, kingRingAttacksCount);

    kingDanger.Increase(color, KingDangerQueenRingAttack, kingRingAttacksCount);

    return packedBonus;
}

int KingAdditionalEvaluation(int squareIndex, int bucket, const u64 opponentPawnAttacks, chess::Color kingSide, const chess::Board &board, const int pieceCount[], coefficients_t &coefficients)
{
    // Virtual mobility (as if Queen)
    const auto mobilityCount = chess::builtin::popcount(
        chess::attacks::queen(static_cast<chess::Square>(squareIndex), __builtin_bswap64(board.occ().getBits())).getBits() &
        (~__builtin_bswap64(board.us(kingSide).getBits())) &
        (~opponentPawnAttacks));

    IncrementCoefficients(coefficients, VirtualKingMobilityBonus.index + mobilityCount, kingSide);

    int packedBonus = VirtualKingMobilityBonus.packed[mobilityCount];

    const auto kingSideOffset = kingSide == chess::Color::WHITE ? 0 : 6;

    // Opposite side rooks or queens on the board
    if (pieceCount[9 - kingSideOffset] + pieceCount[10 - kingSideOffset] != 0)
    {
        // King on open file
        if (((GetPieceSwappingEndianness(board, chess::PieceType::PAWN, chess::Color::WHITE) | GetPieceSwappingEndianness(board, chess::PieceType::PAWN, chess::Color::BLACK)) & FileMasks[squareIndex]) == 0) // isOpenFile
        {
            const auto file = File[squareIndex];

            packedBonus += OpenFileKingPenalty.packed(bucket, file);
            IncrementCoefficients(coefficients, OpenFileKingPenalty.index(bucket, file), kingSide);
        }
        // King on semi-open file
        else if ((GetPieceSwappingEndianness(board, chess::PieceType::PAWN, kingSide) & FileMasks[squareIndex]) == 0) // isSemiOpenFile
        {
            const auto file = File[squareIndex];

            packedBonus += SemiOpenFileKingPenalty.packed(bucket, file);
            IncrementCoefficients(coefficients, SemiOpenFileKingPenalty.index(bucket, file), kingSide);
        }
    }

    // King shield
    const auto kingShield = chess::attacks::king(static_cast<chess::Square>(squareIndex)).getBits() &
                            GetPieceSwappingEndianness(board, chess::PieceType::PAWN, kingSide);
    const auto kingShieldCount = chess::builtin::popcount(kingShield);

    const auto nonAttackedKingShield = kingShield & (~opponentPawnAttacks);
    const auto nonAttackedKingShieldCount = chess::builtin::popcount(nonAttackedKingShield);

    packedBonus += KingShieldBonus.packed * (kingShieldCount - nonAttackedKingShieldCount);
    IncrementCoefficients(coefficients, KingShieldBonus.index, kingSide, (kingShieldCount - nonAttackedKingShieldCount));

    packedBonus += KingShieldNonAttackedBonus.packed * nonAttackedKingShieldCount;
    IncrementCoefficients(coefficients, KingShieldNonAttackedBonus.index, kingSide, nonAttackedKingShieldCount);

    return packedBonus;
}

void WeakKingRingSquares(int kingSquare, const chess::Color &color, KingDanger &kingDanger, const std::array<u64, 12> &attacks, const std::array<u64, 2> &attacksBySide)
{
    const auto offset = color == chess::Color::WHITE ? 0 : 6;

    const auto protectedSquares = attacks[static_cast<int>(chess::PieceType::PAWN) + offset] |
                                  attacks[static_cast<int>(chess::PieceType::KNIGHT) + offset] |
                                  attacks[static_cast<int>(chess::PieceType::BISHOP) + offset] |
                                  attacks[static_cast<int>(chess::PieceType::ROOK) + offset];

    const auto weakSquares = KingRing[kingSquare] & attacksBySide[static_cast<int>(~color)] & (~protectedSquares);
    const auto weakSquaresCount = chess::builtin::popcount(weakSquares);

    kingDanger.Increase(~color, KingDangerWeakRingSquare, weakSquaresCount);
}

int PawnIslands(const u64 bitboard)
{
    auto islandCount = 0;
    auto isIsland = false;

    for (int file = 0; file < 8; ++file)
    {
        auto pawnInRank = false;

        for (int rank = 1; rank < 7; ++rank)
        {
            auto squareIndex = rank * 8 + file;

            if (GetBit(bitboard, squareIndex))
            {
                pawnInRank = true;

                if (!isIsland)
                {
                    isIsland = true;
                    ++islandCount;
                }

                break;
            }
        }

        if (!pawnInRank)
        {
            isIsland = false;
        }
    }

    return islandCount;
}

int DoubledPawns(coefficients_t &coefficients, const u64 whitePawns, const u64 blackPawns)
{
    int packedBonus = 0;

    auto doubledWhitePawns = whitePawns & ShiftUp(whitePawns);

    while (doubledWhitePawns != 0)
    {
        const auto pieceSquareIndex = chess::builtin::lsb(doubledWhitePawns).index();
        ResetLS1B(doubledWhitePawns);

        const auto file = File[pieceSquareIndex];
        packedBonus += DoubledPawnPenalty.packed[file];
        IncrementCoefficients(coefficients, DoubledPawnPenalty.index - DoubledPawnPenalty.start + file, chess::Color::WHITE);
    }

    auto doubledBlackPawns = blackPawns & ShiftUp(blackPawns);

    while (doubledBlackPawns != 0)
    {
        const auto pieceSquareIndex = chess::builtin::lsb(doubledBlackPawns).index();
        ResetLS1B(doubledBlackPawns);

        const auto file = File[pieceSquareIndex];
        packedBonus -= DoubledPawnPenalty.packed[file];
        IncrementCoefficients(coefficients, DoubledPawnPenalty.index - DoubledPawnPenalty.start + file, chess::Color::BLACK);
    }

    return packedBonus;
}

/// The four files closer to the king (a-d, c-f or e-h), and the five ranks closer to its own side
u64 KingFlank(int kingSquare, const chess::Color &color)
{
    const auto kingFile = kingSquare & 7;
    const auto firstFile = kingFile <= 2 ? 0 : (kingFile <= 4 ? 2 : 4);
    const auto ranks =
        color == chess::Color::WHITE
            ? 0xFFFFFFFFFF000000UL
            : 0x000000FFFFFFFFFFUL;

    return (0x0F0F0F0F0F0F0F0FUL << firstFile) & ranks;
}

std::array<u64, 12> CalculateAttacks(const chess::Board &board, std::array<u64, 2> &doubleAttacksBySide)
{
    const auto occupancy = __builtin_bswap64(board.occ().getBits());

    std::array<u64, 12> pieceAttacks = {};
    doubleAttacksBySide = {0, 0};

    for (auto color : {chess::Color::WHITE, chess::Color::BLACK})
    {
        const auto offset = color == chess::Color::WHITE ? 0 : 6;

        u64 sideAttacks = 0;
        const auto addAttacks = [&](const int pieceIndex, const u64 attacks)
        {
            pieceAttacks[pieceIndex + offset] |= attacks;
            doubleAttacksBySide[static_cast<int>(color)] |= sideAttacks & attacks;
            sideAttacks |= attacks;
        };

        auto pawns = GetPieceSwappingEndianness(board, chess::PieceType::PAWN, color);
        while (pawns != 0)
        {
            const auto pieceSquareIndex = chess::builtin::lsb(pawns).index();
            ResetLS1B(pawns);

            // Using oppositeColor here instead of color because of little/big endian
            const auto attacks = chess::attacks::pawn(~color, static_cast<chess::Square>(pieceSquareIndex)).getBits();
            addAttacks(static_cast<int>(chess::PieceType::PAWN), attacks);
        }

        auto knights = GetPieceSwappingEndianness(board, chess::PieceType::KNIGHT, color);
        while (knights != 0)
        {
            const auto pieceSquareIndex = chess::builtin::lsb(knights).index();
            ResetLS1B(knights);

            const auto attacks = chess::attacks::knight(static_cast<chess::Square>(pieceSquareIndex)).getBits();
            addAttacks(static_cast<int>(chess::PieceType::KNIGHT), attacks);
        }

        auto bishops = GetPieceSwappingEndianness(board, chess::PieceType::BISHOP, color);
        while (bishops != 0)
        {
            const auto pieceSquareIndex = chess::builtin::lsb(bishops).index();
            ResetLS1B(bishops);

            const auto attacks = chess::attacks::bishop(static_cast<chess::Square>(pieceSquareIndex), occupancy).getBits();
            addAttacks(static_cast<int>(chess::PieceType::BISHOP), attacks);
        }

        auto rooks = GetPieceSwappingEndianness(board, chess::PieceType::ROOK, color);
        while (rooks != 0)
        {
            const auto pieceSquareIndex = chess::builtin::lsb(rooks).index();
            ResetLS1B(rooks);

            const auto attacks = chess::attacks::rook(static_cast<chess::Square>(pieceSquareIndex), occupancy).getBits();
            addAttacks(static_cast<int>(chess::PieceType::ROOK), attacks);
        }

        auto queens = GetPieceSwappingEndianness(board, chess::PieceType::QUEEN, color);
        while (queens != 0)
        {
            const auto pieceSquareIndex = chess::builtin::lsb(queens).index();
            ResetLS1B(queens);

            const auto attacks = chess::attacks::queen(static_cast<chess::Square>(pieceSquareIndex), occupancy).getBits();
            addAttacks(static_cast<int>(chess::PieceType::QUEEN), attacks);
        }

        auto kings = GetPieceSwappingEndianness(board, chess::PieceType::KING, color);
        while (kings != 0)
        {
            const auto pieceSquareIndex = chess::builtin::lsb(kings).index();
            ResetLS1B(kings);

            const auto attacks = chess::attacks::king(static_cast<chess::Square>(pieceSquareIndex)).getBits();
            addAttacks(static_cast<int>(chess::PieceType::KING), attacks);
        }
    }

    return pieceAttacks;
}

std::array<u64, 2> CalculateSideAttacks(const std::array<u64, 12> &attacks)
{
    std::array<u64, 2> sideAttacks = {0, 0};
    for (auto color : {chess::Color::WHITE, chess::Color::BLACK})
    {
        const auto offset = color == chess::Color::WHITE ? 0 : 6;

        sideAttacks[static_cast<int>(color)] |=
            attacks[0 + offset] |
            attacks[1 + offset] |
            attacks[2 + offset] |
            attacks[3 + offset] |
            attacks[4 + offset] |
            attacks[5 + offset];
    }

    return sideAttacks;
}

int Threats(const chess::Board &board, const chess::Color &color, coefficients_t &coefficients, const std::array<u64, 12> &attacks, const std::array<u64, 2> &attacksBySide)
{
    int packedBonus = 0;

    const auto them = __builtin_bswap64(board.them(color).getBits());

    // Extract attacks
    const auto offset = color == chess::Color::WHITE ? 0 : 6;
    const auto oppositeSideoffset = 6 - offset;

    auto knightThreats = attacks[static_cast<int>(chess::PieceType::KNIGHT) + offset] & them;
    auto bishopThreats = attacks[static_cast<int>(chess::PieceType::BISHOP) + offset] & them;
    auto rookThreats = attacks[static_cast<int>(chess::PieceType::ROOK) + offset] & them;
    auto queenThreats = attacks[static_cast<int>(chess::PieceType::QUEEN) + offset] & them;
    auto kingThreats = attacks[static_cast<int>(chess::PieceType::KING) + offset] & them;

    const auto defendedSquares = attacks[static_cast<int>(chess::PieceType::PAWN) + oppositeSideoffset];

    // Calculate bonus
    auto defendedKnightThreats = knightThreats & defendedSquares;
    while (defendedKnightThreats != 0)
    {
        const auto pieceSquareIndex = chess::builtin::lsb(defendedKnightThreats).index();
        ResetLS1B(defendedKnightThreats);

        const auto attackedPiece = static_cast<int>(board.at(pieceSquareIndex ^ 56).type());

        packedBonus += KnightThreatsBonus_Defended.packed[attackedPiece];
        IncrementCoefficients(coefficients, KnightThreatsBonus_Defended.index - KnightThreatsBonus_Defended.start + attackedPiece, color);
    }

    auto undefendedKnightThreats = knightThreats & (~defendedSquares);
    while (undefendedKnightThreats != 0)
    {
        const auto pieceSquareIndex = chess::builtin::lsb(undefendedKnightThreats).index();
        ResetLS1B(undefendedKnightThreats);

        const auto attackedPiece = static_cast<int>(board.at(pieceSquareIndex ^ 56).type());

        packedBonus += KnightThreatsBonus.packed[attackedPiece];
        IncrementCoefficients(coefficients, KnightThreatsBonus.index - KnightThreatsBonus.start + attackedPiece, color);
    }

    auto defendedBishopThreats = bishopThreats & defendedSquares;
    while (defendedBishopThreats != 0)
    {
        const auto pieceSquareIndex = chess::builtin::lsb(defendedBishopThreats).index();
        ResetLS1B(defendedBishopThreats);

        const auto attackedPiece = static_cast<int>(board.at(pieceSquareIndex ^ 56).type());

        packedBonus += BishopThreatsBonus_Defended.packed[attackedPiece];
        IncrementCoefficients(coefficients, BishopThreatsBonus_Defended.index - BishopThreatsBonus_Defended.start + attackedPiece, color);
    }

    auto undefendedBishopThreats = bishopThreats & (~defendedSquares);
    while (undefendedBishopThreats != 0)
    {
        const auto pieceSquareIndex = chess::builtin::lsb(undefendedBishopThreats).index();
        ResetLS1B(undefendedBishopThreats);

        const auto attackedPiece = static_cast<int>(board.at(pieceSquareIndex ^ 56).type());

        packedBonus += BishopThreatsBonus.packed[attackedPiece];
        IncrementCoefficients(coefficients, BishopThreatsBonus.index - BishopThreatsBonus.start + attackedPiece, color);
    }

    auto defendedRookThreats = rookThreats & defendedSquares;
    while (defendedRookThreats != 0)
    {
        const auto pieceSquareIndex = chess::builtin::lsb(defendedRookThreats).index();
        ResetLS1B(defendedRookThreats);

        const auto attackedPiece = static_cast<int>(board.at(pieceSquareIndex ^ 56).type());

        packedBonus += RookThreatsBonus_Defended.packed[attackedPiece];
        IncrementCoefficients(coefficients, RookThreatsBonus_Defended.index - RookThreatsBonus_Defended.start + attackedPiece, color);
    }

    auto undefendedRookThreats = rookThreats & (~defendedSquares);
    while (undefendedRookThreats != 0)
    {
        const auto pieceSquareIndex = chess::builtin::lsb(undefendedRookThreats).index();
        ResetLS1B(undefendedRookThreats);

        const auto attackedPiece = static_cast<int>(board.at(pieceSquareIndex ^ 56).type());

        packedBonus += RookThreatsBonus.packed[attackedPiece];
        IncrementCoefficients(coefficients, RookThreatsBonus.index - RookThreatsBonus.start + attackedPiece, color);
    }

    auto defendedQueenThreats = queenThreats & defendedSquares;
    while (defendedQueenThreats != 0)
    {
        const auto pieceSquareIndex = chess::builtin::lsb(defendedQueenThreats).index();
        ResetLS1B(defendedQueenThreats);

        const auto attackedPiece = static_cast<int>(board.at(pieceSquareIndex ^ 56).type());

        packedBonus += QueenThreatsBonus_Defended.packed[attackedPiece];
        IncrementCoefficients(coefficients, QueenThreatsBonus_Defended.index - QueenThreatsBonus_Defended.start + attackedPiece, color);
    }

    auto undefendedQueenThreats = queenThreats & (~defendedSquares);
    while (undefendedQueenThreats != 0)
    {
        const auto pieceSquareIndex = chess::builtin::lsb(undefendedQueenThreats).index();
        ResetLS1B(undefendedQueenThreats);

        const auto attackedPiece = static_cast<int>(board.at(pieceSquareIndex ^ 56).type());

        packedBonus += QueenThreatsBonus.packed[attackedPiece];
        IncrementCoefficients(coefficients, QueenThreatsBonus.index - QueenThreatsBonus.start + attackedPiece, color);
    }

    auto defendedKingThreats = kingThreats & defendedSquares;
    while (defendedKingThreats != 0)
    {
        const auto pieceSquareIndex = chess::builtin::lsb(defendedKingThreats).index();
        ResetLS1B(defendedKingThreats);

        const auto attackedPiece = static_cast<int>(board.at(pieceSquareIndex ^ 56).type());

        packedBonus += KingThreatsBonus_Defended.packed[attackedPiece];
        IncrementCoefficients(coefficients, KingThreatsBonus_Defended.index - KingThreatsBonus_Defended.start + attackedPiece, color);
    }

    auto undefendedKingThreats = kingThreats & (~defendedSquares);
    while (undefendedKingThreats != 0)
    {
        const auto pieceSquareIndex = chess::builtin::lsb(undefendedKingThreats).index();
        ResetLS1B(undefendedKingThreats);

        const auto attackedPiece = static_cast<int>(board.at(pieceSquareIndex ^ 56).type());

        packedBonus += KingThreatsBonus.packed[attackedPiece];
        IncrementCoefficients(coefficients, KingThreatsBonus.index - KingThreatsBonus.start + attackedPiece, color);
    }

    // Pawn push threats
    const auto ourPawns = GetPieceSwappingEndianness(board, chess::PieceType::PAWN, color);
    const auto theirPawns = GetPieceSwappingEndianness(board, chess::PieceType::PAWN, ~color);

    const auto nonPawnEnemies = __builtin_bswap64(board.them(color).getBits()) & ~theirPawns;

    const auto safeSquares = ~attacksBySide[static_cast<int>(~color)] |
                             (~attacks[static_cast<int>(chess::PieceType::PAWN) + oppositeSideoffset] & attacksBySide[static_cast<int>(color)]);

    auto pushes = ~__builtin_bswap64(board.occ().getBits()) & PawnPush(ourPawns, color);

    // Double pushes
    u64 thirdRank = color == chess::Color::WHITE ? 280375465082880 : 16711680;
    const auto doublePushes = ~__builtin_bswap64(board.occ().getBits()) & PawnPush(pushes & thirdRank, color);
    pushes |= doublePushes;

    auto safePushes = pushes & safeSquares;
    const auto pushThreats = PawnAttacks(safePushes, color) & nonPawnEnemies;
    const auto pushThreatsCount = chess::builtin::popcount(pushThreats);

    packedBonus += PawnPushThreatBonus.packed * pushThreatsCount;
    IncrementCoefficients(coefficients, PawnPushThreatBonus.index, color, pushThreatsCount);

    // Passed pawn push
    while (safePushes != 0)
    {
        const auto safePush = chess::builtin::lsb(safePushes).index();
        ResetLS1B(safePushes);

        const auto isWhite = color == chess::Color::WHITE;
        const auto passedPawnMask = isWhite ? WhitePassedPawnMasks[safePush] : BlackPassedPawnMasks[safePush];

        if ((passedPawnMask & theirPawns) == 0)
        {
            const auto rank = isWhite ? Rank[safePush] : 7 - Rank[safePush];

            packedBonus += PassedPawnPushBonus.packed[rank];
            IncrementCoefficients(coefficients, PassedPawnPushBonus.index - PassedPawnPushBonus.start + rank, color);
        }
    }

    return packedBonus;
}

/// Squares from where a side can give check safely: those without own pieces that aren't attacked by the enemy,
/// or that are only attacked once, by its king or queen, while being attacked at least twice by that side
u64 SafeCheckSquares(const chess::Board &board, const chess::Color &color, const std::array<u64, 12> &attacks, const std::array<u64, 2> &attacksBySide, const std::array<u64, 2> &doubleAttacksBySide)
{
    const auto side = static_cast<int>(color);
    const auto oppositeSide = static_cast<int>(~color);
    const auto oppositeSideOffset = color == chess::Color::WHITE ? 6 : 0;

    const auto onlyAttackedByKingOrQueen = (attacks[static_cast<int>(chess::PieceType::KING) + oppositeSideOffset] |
                                            attacks[static_cast<int>(chess::PieceType::QUEEN) + oppositeSideOffset]) &
                                           (~doubleAttacksBySide[oppositeSide]);

    return ~__builtin_bswap64(board.us(color).getBits()) &
           (~attacksBySide[oppositeSide] |
            (onlyAttackedByKingOrQueen & doubleAttacksBySide[side]));
}

int Checks(const chess::Board &board, const chess::Color &color, coefficients_t &coefficients, KingDanger &kingDanger, const std::array<u64, 12> &attacks, const std::array<u64, 2> &attacksBySide, const std::array<u64, 2> &doubleAttacksBySide)
{
    int packedBonus = 0;

    const auto offset = color == chess::Color::WHITE ? 0 : 6;
    const auto occupancy = __builtin_bswap64(board.occ().getBits());

    const auto oppositeSideKingSquare = chess::builtin::lsb(GetPieceSwappingEndianness(board, chess::PieceType::KING, ~color)).index();
    const auto safeSquares = SafeCheckSquares(board, color, attacks, attacksBySide, doubleAttacksBySide);

    const std::array<u64, 5> checkThreats = {
        0,
        chess::attacks::knight(oppositeSideKingSquare).getBits(),
        chess::attacks::bishop(oppositeSideKingSquare, occupancy).getBits(),
        chess::attacks::rook(oppositeSideKingSquare, occupancy).getBits(),
        chess::attacks::queen(oppositeSideKingSquare, occupancy).getBits(),
    };

    for (int pieceIndex = static_cast<int>(chess::PieceType::KNIGHT); pieceIndex < static_cast<int>(chess::PieceType::KING); ++pieceIndex)
    {
        const auto checks = attacks[pieceIndex + offset] & checkThreats[pieceIndex];
        const auto checkThreatsCount = chess::builtin::popcount(checks);

        const auto safeChecksCount = chess::builtin::popcount(checks & safeSquares);
        const auto unsafeChecksCount = checkThreatsCount - safeChecksCount;

        packedBonus += SafeCheckBonus.packed[pieceIndex] * safeChecksCount;
        IncrementCoefficients(coefficients, SafeCheckBonus.index + pieceIndex - SafeCheckBonus.start, color, safeChecksCount);

        packedBonus += UnsafeCheckBonus.packed[pieceIndex] * unsafeChecksCount;
        IncrementCoefficients(coefficients, UnsafeCheckBonus.index + pieceIndex - UnsafeCheckBonus.start, color, unsafeChecksCount);

        kingDanger.Increase(color, KingDangerSafeCheck, safeChecksCount, pieceIndex);
        kingDanger.Increase(color, KingDangerUnsafeCheck, unsafeChecksCount, pieceIndex);
    }

    return packedBonus;
}

int AdditionalPieceEvaluation(int pieceSquareIndex, int pieceIndex, int bucket, int oppositeSideBucket, int sameSideKingSquare, int oppositeSideKingSquare, const u64 opponentPawnAttacks, const std::array<u64, 12> &attacks, const chess::Board &board, const chess::Color &color, coefficients_t &coefficients, KingDanger &kingDanger)
{
    switch (pieceIndex)
    {
    case 0:
    case 6:
        return PawnAdditionalEvaluation(pieceSquareIndex, bucket, oppositeSideBucket, sameSideKingSquare, oppositeSideKingSquare, attacks, board, color, coefficients);

    case 1:
    case 7:
        return KnightAdditionalEvaluation(pieceSquareIndex, opponentPawnAttacks, oppositeSideKingSquare, board, color, coefficients, kingDanger);

    case 3:
    case 9:
        return RookAdditionalEvaluation(pieceSquareIndex, bucket, oppositeSideBucket, opponentPawnAttacks, oppositeSideKingSquare, board, color, coefficients, kingDanger);

    case 2:
    case 8:
        return BishopAdditionalEvaluation(pieceSquareIndex, pieceIndex, opponentPawnAttacks, oppositeSideKingSquare, board, color, coefficients, kingDanger);

    case 4:
    case 10:
        return QueenAdditionalEvaluation(pieceSquareIndex, opponentPawnAttacks, oppositeSideKingSquare, board, color, coefficients, kingDanger);

    default:
        return 0;
    }
}

[[nodiscard]] int Lynx::NormalizeScore(const int score)
{
    return (score == 0 || score > 27000 || score < -27000)
               ? score
               : score * 100 / EvalNormalizationCoefficient;
}

[[nodiscard]] static int ScaleEvalWith50MovesDrawDistance(const int eval, const int movesWithoutCaptureOrPawnMove)
{
    return eval * (200 - movesWithoutCaptureOrPawnMove) / 200;
}

bool IsBishopPawnDraw(const chess::Board &board, chess::Color winningSide)
{
    const auto pawns = GetPieceSwappingEndianness(board, chess::PieceType::PAWN, winningSide);

    const bool hasAFilePawn = (pawns & AFile) != 0;
    const bool hasHFilePawn = (pawns & HFile) != 0;

    if (hasAFilePawn == hasHFilePawn)
    {
        return false;
    }

    auto promotionCornerSquare = hasAFilePawn
                                     ? 0  // a8
                                     : 7; // h8

    const auto whiteBlackDiff = 56; // a1 - a8

    // 1 is black is winning
    const auto inverseWinningSide = winningSide == chess::Color::BLACK
                                        ? 1
                                        : 0;

    promotionCornerSquare += inverseWinningSide * whiteBlackDiff;

    const auto defendingKing = chess::builtin::lsb(GetPieceSwappingEndianness(board, chess::PieceType::KING, ~winningSide)).index();

    // Not in the corner or adjacent squares
    if (ChebyshevDistance(promotionCornerSquare, defendingKing) > 1)
    {
        return false;
    }

    const auto bishopSquare = chess::builtin::lsb(GetPieceSwappingEndianness(board, chess::PieceType::BISHOP, winningSide)).index();
    return DifferentColor(bishopSquare, promotionCornerSquare);
}

EvalResult Lynx::get_external_eval_result(const chess::Board &board)
{
    std::vector<std::int16_t> coefficients(numParameters, 0);

    int pieceCount[12] = {}; // Init to zeros

    int packedScore = 0;
    int gamePhase = 0;

    const auto whitePawns = GetPieceSwappingEndianness(board, chess::PieceType::PAWN, chess::Color::WHITE);
    const auto whitePawnAttacks = ShiftUpLeft(whitePawns) | ShiftUpRight(whitePawns);

    const auto blackPawns = GetPieceSwappingEndianness(board, chess::PieceType::PAWN, chess::Color::BLACK);
    const auto blackPawnAttacks = ShiftDownLeft(blackPawns) | ShiftDownRight(blackPawns);

    const auto whiteKing = chess::builtin::lsb(GetPieceSwappingEndianness(board, chess::PieceType::KING, chess::Color::WHITE)).index();
    const auto blackKing = chess::builtin::lsb(GetPieceSwappingEndianness(board, chess::PieceType::KING, chess::Color::BLACK)).index();

    const auto whiteBucket = PSQTBucketLayout[whiteKing];
    const auto blackBucket = PSQTBucketLayout[blackKing ^ 56];

    std::array<u64, 2> doubleAttacksBySide;
    const auto attacks = CalculateAttacks(board, doubleAttacksBySide);
    const auto attacksBySide = CalculateSideAttacks(attacks);

    KingDanger kingDanger;

    // White pieces PSQTs and additional eval, except king
    for (int pieceIndex = 0; pieceIndex < 5; ++pieceIndex)
    {
        // Bitboard copy that we 'empty'
        auto bitboard = GetPieceSwappingEndianness(board, chess::PieceType(static_cast<chess::PieceType::underlying>(pieceIndex)), chess::Color::WHITE);
        // std::cout << pieceIndex << "bb: " << bitboard << std::endl;

        // Pieces protected by pawns bonus
        const auto protectedPiecesByWhitePawns = chess::builtin::popcount(whitePawnAttacks & bitboard);
        packedScore += (PieceProtectedByPawnBonus.packed[pieceIndex] * protectedPiecesByWhitePawns);
        IncrementCoefficients(coefficients, PieceProtectedByPawnBonus.index - PieceProtectedByPawnBonus.start + pieceIndex, chess::Color::WHITE, protectedPiecesByWhitePawns);

        while (bitboard != 0)
        {
            const auto pieceSquareIndex = chess::builtin::lsb(bitboard).index();
            ResetLS1B(bitboard);

            packedScore += PackedPositionalTables(0, whiteBucket, pieceIndex, pieceSquareIndex) + PackedPieceValue(0, whiteBucket, pieceIndex) +
                           PackedPositionalTables(1, blackBucket, pieceIndex, pieceSquareIndex) + PackedPieceValue(1, blackBucket, pieceIndex);
            gamePhase += phaseValues[pieceIndex];

            ++pieceCount[pieceIndex];

            packedScore += AdditionalPieceEvaluation(pieceSquareIndex, pieceIndex, whiteBucket, blackBucket, whiteKing, blackKing, blackPawnAttacks, attacks, board, chess::Color::WHITE, coefficients, kingDanger);

            if (pieceIndex == 0)
            {
                IncrementCoefficients(coefficients,
                                      (48 * whiteBucket) + pieceSquareIndex - 8,
                                      chess::Color::WHITE);

                IncrementCoefficients(coefficients,
                                      enemyKingBaseIndex + (48 * blackBucket) + pieceSquareIndex - 8,
                                      chess::Color::WHITE);
            }
            else
            {
                IncrementCoefficients(
                    coefficients,
                    (48 * PSQTBucketCount) + (64 * PSQTBucketCount * (pieceIndex - 1)) + (64 * whiteBucket) + pieceSquareIndex,
                    chess::Color::WHITE);

                IncrementCoefficients(
                    coefficients,
                    enemyKingBaseIndex + (48 * PSQTBucketCount) + (64 * PSQTBucketCount * (pieceIndex - 1)) + (64 * blackBucket) + pieceSquareIndex,
                    chess::Color::WHITE);
            }
        }
    }

    // Black pieces PSQTs and additional eval, except king

    for (int pieceIndex = 6; pieceIndex < 11; ++pieceIndex)
    {
        const auto tunerPieceIndex = (pieceIndex - 6); // [0, 5]
        // Bitboard copy that we 'empty'
        auto bitboard = GetPieceSwappingEndianness(board, chess::PieceType(static_cast<chess::PieceType::underlying>(tunerPieceIndex)), chess::Color::BLACK);

        // Pieces protected by pawns bonus
        const auto protectedPiecesByBlackPawns = chess::builtin::popcount(blackPawnAttacks & bitboard);
        packedScore -= (PieceProtectedByPawnBonus.packed[tunerPieceIndex] * protectedPiecesByBlackPawns);
        IncrementCoefficients(coefficients, PieceProtectedByPawnBonus.index - PieceProtectedByPawnBonus.start + tunerPieceIndex, chess::Color::BLACK, protectedPiecesByBlackPawns);

        while (bitboard != 0)
        {
            const auto pieceSquareIndex = chess::builtin::lsb(bitboard).index();
            ResetLS1B(bitboard);

            packedScore += PackedPositionalTables(0, blackBucket, pieceIndex, pieceSquareIndex) - PackedPieceValue(0, blackBucket, tunerPieceIndex) +
                           PackedPositionalTables(1, whiteBucket, pieceIndex, pieceSquareIndex) - PackedPieceValue(1, whiteBucket, tunerPieceIndex);
            gamePhase += phaseValues[tunerPieceIndex];

            ++pieceCount[pieceIndex];

            packedScore -= AdditionalPieceEvaluation(pieceSquareIndex, pieceIndex, blackBucket, whiteBucket, blackKing, whiteKing, whitePawnAttacks, attacks, board, chess::Color::BLACK, coefficients, kingDanger);

            if (pieceIndex == 6)
            {
                IncrementCoefficients(coefficients,
                                      (48 * blackBucket) + (pieceSquareIndex ^ 56) - 8,
                                      chess::Color::BLACK);

                IncrementCoefficients(coefficients,
                                      enemyKingBaseIndex + (48 * whiteBucket) + (pieceSquareIndex ^ 56) - 8,
                                      chess::Color::BLACK);
            }
            else
            {
                IncrementCoefficients(
                    coefficients,
                    (48 * PSQTBucketCount) + (64 * PSQTBucketCount * (tunerPieceIndex - 1)) + (64 * blackBucket) + (pieceSquareIndex ^ 56),
                    chess::Color::BLACK);

                IncrementCoefficients(
                    coefficients,
                    enemyKingBaseIndex + (48 * PSQTBucketCount) + (64 * PSQTBucketCount * (tunerPieceIndex - 1)) + (64 * whiteBucket) + (pieceSquareIndex ^ 56),
                    chess::Color::BLACK);
            }
        }
    }

    // Kings
    packedScore += PackedPositionalTables(0, whiteBucket, 5, whiteKing) +
                   PackedPositionalTables(0, blackBucket, 11, blackKing) +
                   PackedPositionalTables(1, blackBucket, 5, whiteKing) +
                   PackedPositionalTables(1, whiteBucket, 11, blackKing) +
                   KingAdditionalEvaluation(whiteKing, whiteBucket, blackPawnAttacks, chess::Color::WHITE, board, pieceCount, coefficients) -
                   KingAdditionalEvaluation(blackKing, blackBucket, whitePawnAttacks, chess::Color::BLACK, board, pieceCount, coefficients);

    IncrementCoefficients(
        coefficients,
        (48 * PSQTBucketCount) + (64 * PSQTBucketCount * 4) + (64 * whiteBucket) + whiteKing,
        chess::Color::WHITE);

    IncrementCoefficients(
        coefficients,
        (48 * PSQTBucketCount) + (64 * PSQTBucketCount * 4) + (64 * blackBucket) + (blackKing ^ 56),
        chess::Color::BLACK);

    IncrementCoefficients(
        coefficients,
        enemyKingBaseIndex + (48 * PSQTBucketCount) + (64 * PSQTBucketCount * 4) + (64 * blackBucket) + whiteKing,
        chess::Color::WHITE);

    IncrementCoefficients(
        coefficients,
        enemyKingBaseIndex + (48 * PSQTBucketCount) + (64 * PSQTBucketCount * 4) + (64 * whiteBucket) + (blackKing ^ 56),
        chess::Color::BLACK);

    // King mobility
    const auto whiteKingAttacks = chess::attacks::king(static_cast<chess::Square>(whiteKing)).getBits();
    const auto whiteMobilityCount = chess::builtin::popcount(
        whiteKingAttacks &
        (~whitePawns) &
        (~blackPawnAttacks));

    packedScore += KingMobilityBonus.packed[whiteMobilityCount];
    IncrementCoefficients(coefficients, KingMobilityBonus.index + whiteMobilityCount - KingMobilityBonus.start, chess::Color::WHITE);

    const auto blackKingAttacks = chess::attacks::king(static_cast<chess::Square>(blackKing)).getBits();
    const auto blackMobilityCount = chess::builtin::popcount(
        blackKingAttacks &
        (~blackPawns) &
        (~whitePawnAttacks));

    packedScore -= KingMobilityBonus.packed[blackMobilityCount];
    IncrementCoefficients(coefficients, KingMobilityBonus.index + blackMobilityCount - KingMobilityBonus.start, chess::Color::BLACK);

    // Bishop pair bonus
    const auto whiteBishops = GetPieceSwappingEndianness(board, chess::PieceType::BISHOP, chess::Color::WHITE);
    const auto blackBishops = GetPieceSwappingEndianness(board, chess::PieceType::BISHOP, chess::Color::BLACK);

    // Pawn king ring attacks
    const auto whiteKingRing = KingRing[whiteKing];
    const auto blackKingRing = KingRing[blackKing];

    const auto whitePawnKingRingAttacks = chess::builtin::popcount(whitePawnAttacks & blackKingRing);
    const auto blackPawnKingRingAttacks = chess::builtin::popcount(blackPawnAttacks & whiteKingRing);

    kingDanger.Increase(chess::Color::WHITE, KingDangerPawnRingAttack, whitePawnKingRingAttacks);
    kingDanger.Increase(chess::Color::BLACK, KingDangerPawnRingAttack, blackPawnKingRingAttacks);

    packedScore += PawnKingRingAttacksBonus.packed * whitePawnKingRingAttacks;
    IncrementCoefficients(coefficients, PawnKingRingAttacksBonus.index, chess::Color::WHITE, whitePawnKingRingAttacks);

    packedScore -= PawnKingRingAttacksBonus.packed * blackPawnKingRingAttacks;
    IncrementCoefficients(coefficients, PawnKingRingAttacksBonus.index, chess::Color::BLACK, blackPawnKingRingAttacks);

    // Weak king ring squares
    WeakKingRingSquares(whiteKing, chess::Color::WHITE, kingDanger, attacks, attacksBySide);
    WeakKingRingSquares(blackKing, chess::Color::BLACK, kingDanger, attacks, attacksBySide);

    // Bishop pair bonus
    if (chess::builtin::popcount(whiteBishops) >= 2)
    {
        packedScore += BishopPairBonus.packed;
        IncrementCoefficients(coefficients, BishopPairBonus.index, chess::Color::WHITE);
    }

    if (chess::builtin::popcount(blackBishops) >= 2)
    {
        packedScore -= BishopPairBonus.packed;
        IncrementCoefficients(coefficients, BishopPairBonus.index, chess::Color::BLACK);
    }

    // Pieces attacked by pawns bonus
    const auto attackedPiecesByBlackPawns = chess::builtin::popcount(blackPawnAttacks & __builtin_bswap64(board.us(chess::Color::WHITE).getBits()) /*&(~GetPieceSwappingEndianness(board, chess::PieceType::PAWN, chess::Color::WHITE))*/);
    const auto attackedPiecesByWhitePawns = chess::builtin::popcount(whitePawnAttacks & __builtin_bswap64(board.us(chess::Color::BLACK).getBits()) /*&(~GetPieceSwappingEndianness(board, chess::PieceType::PAWN, chess::Color::BLACK))*/);

    IncrementCoefficients(coefficients, PieceAttackedByPawnPenalty.index, chess::Color::WHITE, attackedPiecesByBlackPawns);
    IncrementCoefficients(coefficients, PieceAttackedByPawnPenalty.index, chess::Color::BLACK, attackedPiecesByWhitePawns);

    packedScore += (PieceAttackedByPawnPenalty.packed * attackedPiecesByBlackPawns) -
                   (PieceAttackedByPawnPenalty.packed * attackedPiecesByWhitePawns);

    // Pawn islands
    const auto whitePawnIslands = PawnIslands(whitePawns);
    const auto blackPawnIslands = PawnIslands(blackPawns);

    packedScore += PawnIslandsBonus.packed[whitePawnIslands] - PawnIslandsBonus.packed[blackPawnIslands];
    IncrementCoefficients(coefficients, PawnIslandsBonus.index + whitePawnIslands - PawnIslandsBonus.start, chess::Color::WHITE);
    IncrementCoefficients(coefficients, PawnIslandsBonus.index + blackPawnIslands - PawnIslandsBonus.start, chess::Color::BLACK);

    packedScore += DoubledPawns(coefficients, whitePawns, blackPawns);

    // Threats
    packedScore += Threats(board, chess::Color::WHITE, coefficients, attacks, attacksBySide);
    packedScore -= Threats(board, chess::Color::BLACK, coefficients, attacks, attacksBySide);

    // Checks
    packedScore += Checks(board, chess::Color::WHITE, coefficients, kingDanger, attacks, attacksBySide, doubleAttacksBySide);
    packedScore -= Checks(board, chess::Color::BLACK, coefficients, kingDanger, attacks, attacksBySide, doubleAttacksBySide);

    // The tuner's linear model (coefficients . initial parameters) must reproduce the engine's packed score exactly.
    // Catches get_initial_parameters() vs coefficient layout/value mismatches, and packed terms without coefficients
    assert(LinearPackedScoreMatches(coefficients, packedScore));

    for (const auto &color : {chess::Color::WHITE, chess::Color::BLACK})
    {
        const auto side = static_cast<int>(color);
        const auto oppositeSide = static_cast<int>(~color);
        const auto flank = KingFlank(color == chess::Color::WHITE ? blackKing : whiteKing, ~color);

        kingDanger.Increase(color, KingDangerFlankAttack, chess::builtin::popcount(flank & attacksBySide[side]));
        kingDanger.Increase(color, KingDangerFlankDoubleAttack, chess::builtin::popcount(flank & doubleAttacksBySide[side]));
        kingDanger.Increase(color, KingDangerFlankDefense, chess::builtin::popcount(flank & attacksBySide[oppositeSide]));
        kingDanger.Increase(color, KingDangerFlankDoubleDefense, chess::builtin::popcount(flank & doubleAttacksBySide[oppositeSide]));

        if (GetPieceSwappingEndianness(board, chess::PieceType::QUEEN, color) == 0)
        {
            kingDanger.Increase(color, KingDangerNoQueen, 1);
        }
    }

    packedScore += kingDanger.Score();

    // Debugging eval
    // return EvalResult{
    //     std::move(coefficients),
    //     (double)(board.sideToMove() == chess::Color::WHITE
    //                  ? eval
    //                  : -eval)};

    // Check if drawn position due to lack of material

    const int maxPhase = 24;

    if (gamePhase > maxPhase) // Early promotions
    {
        gamePhase = maxPhase;
    }

    const int endGamePhase = maxPhase - gamePhase;

    const auto middleGameScore = UnpackMG(packedScore);
    const auto endGameScore = UnpackEG(packedScore);
    int eval = ((middleGameScore * gamePhase) + (endGameScore * endGamePhase)) / maxPhase;

    const int totalPawnsCount = board.pieces(chess::PieceType::PAWN, chess::Color::WHITE).count() +
                                board.pieces(chess::PieceType::PAWN, chess::Color::BLACK).count();

    if (gamePhase <= 5)
    {
        // Pawnless endgames with few pieces
        if (totalPawnsCount == 0)
        {
            switch (gamePhase)
            {
            case 5:
            {
                // RB vs R, RN vs R - scale it down due to the chances of it being a draw
                if (pieceCount[static_cast<int>(chess::PieceType::ROOK)] == 1 &&
                    pieceCount[static_cast<int>(chess::PieceType::ROOK) + 6] == 1)
                {
                    eval >>= 1; // /2
                }

                break;
            }
            case 4:
            {
                // Rook vs 2 minors and R vs r should be a draw
                if (
                    (pieceCount[static_cast<int>(chess::PieceType::ROOK)] != 0 &&
                     (pieceCount[static_cast<int>(chess::PieceType::BISHOP)] + pieceCount[static_cast<int>(chess::PieceType::KNIGHT)] == 0)) ||
                    ((pieceCount[static_cast<int>(chess::PieceType::ROOK) + 6] != 0 &&
                      (pieceCount[static_cast<int>(chess::PieceType::BISHOP) + 6] + pieceCount[static_cast<int>(chess::PieceType::KNIGHT) + 6] == 0))))
                {
                    eval >>= 1; // /2
                }

                break;
            }
            case 3:
            {
                const auto winningSideOffset = PieceOffset(eval >= 0);

                if (pieceCount[1 + winningSideOffset] == 2) // NN vs N, NN vs B
                {
                    return EvalResult{
                        std::move(coefficients),
                        (double)0,
                        1,
                        std::move(kingDanger.coefficients)};
                }

                // Rook vs a minor is a draw
                // Without rooks, only BB vs N is a win and BN vs N can have some chances

                eval >>= 1; // /2

                break;
            }
            case 2:
            {
                if (pieceCount[1] + pieceCount[7] == 2     // NN vs -, N vs N
                    || pieceCount[1] + pieceCount[2] == 1) // B vs N, B vs B
                {
                    return EvalResult{
                        std::move(coefficients),
                        (double)0,
                        1,
                        std::move(kingDanger.coefficients)};
                }

                break;
            }
            case 1:
            case 0:
            {
                return EvalResult{
                    std::move(coefficients),
                    (double)0,
                    1,
                    std::move(kingDanger.coefficients)};
            }
            }
        }
        else
        {
            const auto winningSide = eval >= 0 ? chess::Color::WHITE : chess::Color::BLACK;

            if (gamePhase == 1)
            {
                if (GetPieceSwappingEndianness(board, chess::PieceType::BISHOP, winningSide) != 0 &&
                    (GetPieceSwappingEndianness(board, chess::PieceType::PAWN, winningSide) & NotAorH) == 0)
                {
                    if (IsBishopPawnDraw(board, winningSide))
                    {
                        return EvalResult{
                            std::move(coefficients),
                            (double)0,
                            1,
                            std::move(kingDanger.coefficients)};
                    }

                    // We can reduce the rest of positions, i.e. if the king hasn't reached the corner
                    // This also reduces won positions, but it shouldn't matter
                    eval >>= 1; // /2
                }
            }
            else if (gamePhase == 2)
            {
                if (totalPawnsCount == 1)
                {
                    eval >>= 1; // /2
                }

                const auto whiteBishops = GetPieceSwappingEndianness(board, chess::PieceType::BISHOP, chess::Color::WHITE);
                const auto blackBishops = GetPieceSwappingEndianness(board, chess::PieceType::BISHOP, chess::Color::BLACK);

                // Opposite color bishop endgame with pawns are even more drawish
                if (whiteBishops > 0 && blackBishops > 0 &&
                    DarkSquares[chess::builtin::lsb(whiteBishops).index()] != DarkSquares[chess::builtin::lsb(blackBishops).index()])
                {
                    eval >>= 1; // /2
                }
            }
        }
    }

    // Endgame scaling with pawn count
    eval = (int)(eval * ((80 + (totalPawnsCount * 7)) / 128.0));

    // 50 moves rule distance scaling
    eval = ScaleEvalWith50MovesDrawDistance(eval, 0);

    eval = std::clamp(eval, MinEval, MaxEval);

    // Always white's perspective
    return EvalResult{
        std::move(coefficients),
        (double)eval,
        1,
        std::move(kingDanger.coefficients)};
}

#endif // LYNX_H
