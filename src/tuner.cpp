#include "tuner.h"
#include "config.h"
#include "threadpool.h"
#include "external/chess.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace std;
using namespace std::chrono;
using namespace Tuner;

#ifndef TAPERED
static_assert(false, "Tuner requires TAPERED to be defined")
#endif

// Optional: non-linear king danger, for engines whose eval includes in the midgame score
//   AdjustKingDanger(black king danger) - AdjustKingDanger(white king danger),
//   each danger being a linear combination of parameters.
// Requirements: populate EvalResult::king_danger_coefficients and define:
// - king_danger_index(): index of the first king danger parameter. They're the last ones and have no linear coefficients
// - king_danger_activation(danger) and its derivative, king_danger_derivative(danger)
// - king_danger_start_epoch, optional, 0 by default: first epoch where those parameters are tuned, keeping their current values until then.
// Tuning always start from their current values, even with retune_from_zero, to prevent them from getting stick in some poo local optimum
// Engines that do not define these members are unaffected.
template <class T> int32_t king_danger_index()
{
    if constexpr (requires { T::king_danger_index(); }) return T::king_danger_index();
    else return 0;
}
template <class T> constexpr int32_t king_danger_start_epoch()
{
    if constexpr (requires { T::king_danger_start_epoch; }) return T::king_danger_start_epoch;
    else return 0;
}
template <class T> int32_t linear_parameter_count(const int32_t parameter_count)
{
    if constexpr (requires { T::king_danger_index(); }) return T::king_danger_index();
    else return parameter_count;
}
template <class T> tune_t king_danger_activation(const tune_t danger)
{
    if constexpr (requires { T::king_danger_activation(danger); }) return T::king_danger_activation(danger);
    else return 0;
}
template <class T> tune_t king_danger_derivative(const tune_t danger)
{
    if constexpr (requires { T::king_danger_derivative(danger); }) return T::king_danger_derivative(danger);
    else return 0;
}

struct WdlMarker
{
    string marker;
    tune_t wdl;
};

using parameter_index_t = uint16_t;

/*
 *  A position: its result, its phase, and how many indices it has in EntryBlock::indices.
 *
 *  Example, position A:
 *  - White uses parameter #12 once and parameter #40 twice.
 *  - Black uses parameter #7 once.
 *  - White's attacks count king danger parameter #3 five times.
 *
 *                                    Indices (not stored here)
 *    white_count       = 3           #12 #40 #40
 *    black_count       = 1           #7
 *    king_danger_count = { 1, 0 }    danger #3 x5 (index and count packed together, so it's only 1)
 */
struct Entry
{
    float wdl;
    float additional_score;
#if TAPERED
    float endgame_scale;
    uint8_t phase;
#endif
    bool white_to_move;
    uint16_t white_count;
    uint16_t black_count;
    array<uint8_t, 2> king_danger_count;
};

/*
 *  Up to block_size consecutive positions, and the indices of all of them, one position after the other.
 *
 *  Example, position A from Entry, followed by a position B.
 *  The numbers in entries are { white_count, black_count, king_danger_count }:
 *
 *    entries    A { 3, 1, { 1, 0 } }                 B { 1, 2, { 0, 0 } }   ...
 *               │                                    │
 *               ▼                                    ▼
 *    indices  [ #12 #40 #40 │ #7    │ danger #3 x5 ║ #12   │ #7 #9 ║ ... ]
 *               White         Black   White's king   White   Black
 *                                     danger
 *               └───────── A: 3 + 1 + 1 + 0 ─────┘   └─ B: 1 + 2 ─┘
 *
 *  No offsets: B starts where A ends, 5 indices later (get_index_count).
 */
struct EntryBlock
{
    vector<Entry> entries;
    vector<parameter_index_t> indices;
};

constexpr int64_t load_size = 128 * block_size; // Lines in memory at once

// Index after the first king danger parameter in the high byte, count in the low one
static parameter_index_t pack_king_danger(const size_t index, const int16_t count)
{
    if (index > std::numeric_limits<uint8_t>::max() || count != static_cast<int8_t>(count))
    {
        throw runtime_error("King danger parameter or count out of range");
    }

    return static_cast<parameter_index_t>((index << 8) | static_cast<uint8_t>(count));
}

static int32_t unpack_index(const parameter_index_t packed) { return packed >> 8; }
static int32_t unpack_count(const parameter_index_t packed) { return static_cast<int8_t>(packed); }

// A count that doesn't fit would make every index after it be read from the wrong place
template<typename T>
static T checked_count(const size_t count)
{
    if (count > std::numeric_limits<T>::max())
    {
        throw runtime_error("Too many parameter counts in a position");
    }

    return static_cast<T>(count);
}

static const array<WdlMarker, 4> markers
{
    WdlMarker{"1.0", 1},

    WdlMarker{"1-0", 1},
    WdlMarker{"1/2-1/2", 0.5},
    WdlMarker{"0-1", 0}
};

// Markers have to be separate words: 1.0 isn't the result in scores such as 1.05 or 11.03
static bool has_marker(const string& original_fen, const string& marker)
{
    const auto is_word = [&](const size_t pos)
    {
        return pos < original_fen.size() && (isalnum(original_fen[pos]) || original_fen[pos] == '.' || original_fen[pos] == '-' || original_fen[pos] == '/');
    };

    for (auto pos = original_fen.find(marker); pos != string::npos; pos = original_fen.find(marker, pos + 1))
    {
        if (!is_word(pos - 1) && !is_word(pos + marker.size()))
        {
            return true;
        }
    }
    return false;
}

static tune_t get_fen_wdl(const string& original_fen, const bool original_white_to_move, const bool side_to_move_wdl)
{
    tune_t wdl;
    bool marker_found = false;
    for (auto& marker : markers)
    {
        if (has_marker(original_fen, marker.marker))
        {
            if (marker_found)
            {
                cout << "WDL marker already found on line " << original_fen << endl;
                throw std::runtime_error("WDL marker already found");
            }
            marker_found = true;
            wdl = marker.wdl;
        }
    }

    if(!marker_found)
    {
        stringstream ss(original_fen);
        while (!ss.eof())
        {
            string word;
            ss >> word;
            if (word.starts_with("0."))
            {
                wdl = stod(word);
                marker_found = true;
            }
            else if (word.starts_with("[0."))
            {
                wdl = stod(word.substr(1, word.size() - 2));
                marker_found = true;
            }
        }
    }

    if (!marker_found)
    {
        cout << "WDL marker not found on line " << original_fen << endl;
        throw std::runtime_error("WDL marker not found");
    }

    if(!original_white_to_move && side_to_move_wdl)
    {
        wdl = 1 - wdl;
    }

    return wdl;
}

static bool get_fen_color_to_move(const string& fen)
{
    auto space_pos = fen.find(' ');
    if (space_pos != string::npos && space_pos + 1 < fen.size())
    {
        return fen[space_pos + 1] == 'w';
    }
    return true;
}

static void print_elapsed(high_resolution_clock::time_point start)
{
    const auto now = high_resolution_clock::now();
    const auto elapsed = now - start;
    const auto elapsed_seconds = duration_cast<seconds>(elapsed).count();
     cout << "[" << elapsed_seconds << "s]" << std::endl;
}

static void get_parameter_indices(const EvalResult& eval_result, vector<parameter_index_t>& indices, Entry& entry, int32_t parameter_count)
{
    const auto& coefficients = eval_result.coefficients;
    if(static_cast<int32_t>(coefficients.size()) != parameter_count)
    {
        throw runtime_error("Parameter count mismatch");
    }

    const auto white_start = indices.size();
    for_each_coefficient(coefficients, [&](const size_t index, const int16_t coefficient)
    {
        if (coefficient > 0)
        {
            indices.insert(indices.end(), coefficient, static_cast<parameter_index_t>(index));
        }
    });

    const auto black_start = indices.size();
    for_each_coefficient(coefficients, [&](const size_t index, const int16_t coefficient)
    {
        if (coefficient < 0)
        {
            indices.insert(indices.end(), -coefficient, static_cast<parameter_index_t>(index));
        }
    });

    entry.white_count = checked_count<uint16_t>(black_start - white_start);
    entry.black_count = checked_count<uint16_t>(indices.size() - black_start);

    for (size_t side = 0; side < eval_result.king_danger_coefficients.size(); side++)
    {
        const auto king_danger_start = indices.size();
        for_each_coefficient(eval_result.king_danger_coefficients[side], [&](const size_t index, const int16_t coefficient)
        {
            indices.push_back(pack_king_danger(index, coefficient));
        });
        entry.king_danger_count[side] = checked_count<uint8_t>(indices.size() - king_danger_start);
    }
}

#if TAPERED
static tune_t king_danger_eval(const Entry& entry, const parameter_index_t* king_danger_indices, const parameters_t& parameters, array<tune_t, 2>& danger)
{
    tune_t score = 0;
    const auto first_index = king_danger_index<TuneEval>();

    for (size_t side = 0; side < danger.size(); side++)
    {
        danger[side] = 0;
        for (uint8_t i = 0; i < entry.king_danger_count[side]; i++)
        {
            const auto packed = king_danger_indices[i];
            danger[side] += unpack_count(packed) * parameters[first_index + unpack_index(packed)][static_cast<int32_t>(PhaseStages::Midgame)];
        }

        const auto activation = king_danger_activation<TuneEval>(danger[side]);
        score += side == 0 ? activation : -activation;

        king_danger_indices += entry.king_danger_count[side];
    }

    return score;
}
#endif

// Also returns the king danger caused by each side
static tune_t linear_eval(const Entry& entry, const parameter_index_t* indices, const parameters_t& parameters, array<tune_t, 2>& king_danger)
{
    const auto* black_indices = indices + entry.white_count;
    const auto* end = black_indices + entry.black_count;

#if TAPERED
    tune_t midgame = 0;
    tune_t endgame = 0;
    for (const auto* index = indices; index < black_indices; index++)
    {
        midgame += parameters[*index][static_cast<int32_t>(PhaseStages::Midgame)];
        endgame += parameters[*index][static_cast<int32_t>(PhaseStages::Endgame)];
    }
    for (const auto* index = black_indices; index < end; index++)
    {
        midgame -= parameters[*index][static_cast<int32_t>(PhaseStages::Midgame)];
        endgame -= parameters[*index][static_cast<int32_t>(PhaseStages::Endgame)];
    }
    midgame += king_danger_eval(entry, end, parameters, king_danger);

    return entry.additional_score + (midgame * entry.phase + endgame * entry.endgame_scale * (24 - entry.phase)) / 24;
#else
    tune_t score = entry.additional_score;
    for (const auto* index = indices; index < black_indices; index++)
    {
        score += parameters[*index];
    }
    for (const auto* index = black_indices; index < end; index++)
    {
        score -= parameters[*index];
    }
    return score;
#endif
}

static tune_t linear_eval(const Entry& entry, const parameter_index_t* indices, const parameters_t& parameters)
{
    array<tune_t, 2> king_danger;
    return linear_eval(entry, indices, parameters, king_danger);
}

static int32_t get_phase(const string& fen)
{
    int32_t phase = 0;
    auto stop = false;
    for(const char ch : fen)
    {
        if(stop)
        {
            break;
        }

        switch (ch)
        {
        case 'n':
        case 'N':
            phase += 1;
            break;
        case 'b':
        case 'B':
            phase += 1;
            break;
        case 'r':
        case 'R':
            phase += 2;
            break;
        case 'q':
        case 'Q':
            phase += 4;
            break;
        case 'p':
        case '/':
        case '1':
        case '2':
        case '3':
        case '4':
        case '5':
        case '6':
        case '7':
        case '8':
            break;
        case ' ':
            stop = true;
            break;
        }
    }
    return phase;
}

static int32_t get_phase(const chess::Board& board)
{
    int32_t phase = 0;

    for(uint8_t square_num = 0; square_num < 64; ++square_num)
    {
        const auto square = static_cast<chess::Square>(square_num);
        const auto piece = board.at(square);
        switch (piece)
        {
        case chess::Piece(chess::Piece::WHITEKNIGHT):
        case chess::Piece(chess::Piece::WHITEBISHOP):
        case chess::Piece(chess::Piece::BLACKKNIGHT):
        case chess::Piece(chess::Piece::BLACKBISHOP):
            phase += 1;
            break;
        case chess::Piece(chess::Piece::WHITEROOK):
        case chess::Piece(chess::Piece::BLACKROOK):
            phase += 2;
            break;
        case chess::Piece(chess::Piece::WHITEQUEEN):
        case chess::Piece(chess::Piece::BLACKQUEEN):
            phase += 4;
            break;
        }
    }

    return phase;
}

static size_t get_index_count(const Entry& entry)
{
    return entry.white_count + entry.black_count + entry.king_danger_count[0] + entry.king_danger_count[1];
}

static size_t get_entry_count(const vector<EntryBlock>& blocks)
{
    size_t count = 0;
    for (const auto& block : blocks)
    {
        count += block.entries.size();
    }
    return count;
}

static void print_statistics(const parameters_t& parameters, const vector<EntryBlock>& blocks)
{
    const auto entry_count = get_entry_count(blocks);
    array<size_t, 2> wins{};
    array<size_t, 2> draws{};
    array<size_t, 2> losses{};
    array<size_t, 2> total{};
    array<tune_t, 2> wdls{};

    size_t min_parameters = std::numeric_limits<uint64_t>::max();
    size_t max_parameters = 0;
    size_t total_parameters = 0;

    for(const auto& block : blocks)
    {
        for(const auto& entry : block.entries)
        {
            if(entry.wdl == 1)
            {
                wins[entry.white_to_move]++;
            }
            else if(entry.wdl == 0.5)
            {
                draws[entry.white_to_move]++;
            }
            else if (entry.wdl == 0.0)
            {
                losses[entry.white_to_move]++;
            }
            total[entry.white_to_move]++;
            wdls[entry.white_to_move] += entry.wdl;

            const size_t parameter_count = entry.white_count + entry.black_count;
            min_parameters = min(min_parameters, parameter_count);
            max_parameters = max(max_parameters, parameter_count);
            total_parameters += parameter_count;
        }
    }

    cout << "Dataset statistics:" << endl;
    cout << "Total positions: " << entry_count << endl;
    for(int color = 1; color >= 0; color--)
    {
        const auto color_name = color ? "White" : "Black";
        cout << color_name << ": " << total[color] << " (" << (total[color] * 100.0 / entry_count) << "%)" << endl;
        cout << color_name << " 1.0: " << wins[color] << " (" << (wins[color] * 100.0 / entry_count) << "%)" << endl;
        cout << color_name << " 0.5: " << draws[color] << " (" << (draws[color] * 100.0 / entry_count) << "%)" << endl;
        cout << color_name << " 0.0: " << losses[color] << " (" << (losses[color] * 100.0 / entry_count) << "%)" << endl;
        cout << color_name << " avg: " << wdls[color] / total[color] << endl;
    }

    auto avg_parameters = static_cast<tune_t>(total_parameters) / entry_count;
    cout << "Parameters total: " << parameters.size() << endl;
    cout << "Parameters min: " << min_parameters << endl;
    cout << "Parameters max: " << max_parameters << endl;
    cout << "Parameters avg: " << avg_parameters << endl;

    cout << endl;
}

constexpr tune_t inf = 1 << 20;
struct PvEntry
{
    array<chess::Move, 64> moves{};
    int32_t length = 0;
};
using pv_table_t = array<PvEntry, 64>;

static int32_t get_piece_value(const chess::Piece piece)
{
    switch (piece)
    {
    case chess::Piece(chess::Piece::WHITEPAWN):
    case chess::Piece(chess::Piece::BLACKPAWN):
        return 100;
    case chess::Piece(chess::Piece::WHITEKNIGHT):
    case chess::Piece(chess::Piece::BLACKKNIGHT):
        return 300;
    case chess::Piece(chess::Piece::WHITEBISHOP):
    case chess::Piece(chess::Piece::BLACKBISHOP):
        return 300;
    case chess::Piece(chess::Piece::WHITEROOK):
    case chess::Piece(chess::Piece::BLACKROOK):
        return 500;
    case chess::Piece(chess::Piece::WHITEQUEEN):
    case chess::Piece(chess::Piece::BLACKQUEEN):
        return 900;
    case chess::Piece(chess::Piece::WHITEKING):
    case chess::Piece(chess::Piece::BLACKKING):
    case chess::Piece(chess::Piece::NONE):
        return 0;
        //throw std::runtime_error("Invalid piece for value");
    }
}

static int32_t mvv_lva(const chess::Board& board, const chess::Move move)
{
    const auto from = move.from();
    const auto to = move.to();
    const auto piece = board.at(from);
    chess::Piece takes;
    const auto type = move.typeOf();
    if(type == chess::Move::ENPASSANT)
    {
        takes = board.sideToMove() == chess::Color::WHITE ? chess::Piece::BLACKPAWN : chess::Piece::WHITEPAWN;
    }
    else
    {
        takes = board.at(to);
    }

    auto score = get_piece_value(takes);
    score <<= 16;
    score -= get_piece_value(piece);
    return score;
}

static tune_t quiescence(chess::Board& board, const parameters_t& parameters, pv_table_t& pv_table, vector<parameter_index_t>& scratch, tune_t alpha, tune_t beta, const int32_t ply)
{
    pv_table[ply].length = 0;

    EvalResult eval_result;
    if constexpr (TuneEval::supports_external_chess_eval)
    {
        eval_result = TuneEval::get_external_eval_result(board);
    }
    else
    {
        auto fen = board.getFen();
        eval_result = TuneEval::get_fen_eval_result(fen);
    }

    scratch.clear();
    Entry entry;
    entry.white_to_move = board.sideToMove() == chess::Color::WHITE;
#if TAPERED
    entry.endgame_scale = eval_result.endgame_scale;
#endif
    get_parameter_indices(eval_result, scratch, entry, static_cast<int32_t>(parameters.size()));
#if TAPERED
    entry.phase = get_phase(board);
#endif
    entry.additional_score = 0;
    tune_t eval = linear_eval(entry, scratch.data(), parameters);

    if(!entry.white_to_move)
    {
        eval = -eval;
    }

    if (eval >= beta)
    {
        return eval;
    }

    if (eval > alpha)
    {
        alpha = eval;
    }

    chess::Movelist moves;
    chess::movegen::legalmoves<chess::movegen::MoveGenType::CAPTURE>(moves, board);
    array<int32_t, 64> move_scores;
    for (int32_t move_index = 0; move_index < moves.size(); move_index++)
    {
        move_scores[move_index] = mvv_lva(board, moves[move_index]);
    }

    if(moves.size() == 0)
    {
        return alpha;
    }

    tune_t best_score = alpha;
    auto best_move = chess::Move(chess::Move::NO_MOVE);
    //for (const auto& move : movelist) {
    for(int32_t move_index = 0; move_index < moves.size(); move_index++)
    {
        int32_t best_move_score = 0;
        int32_t best_move_index = 0;
        for(auto i = move_index; i < moves.size(); i++)
        {
            if(move_scores[i] > best_move_score)
            {
                best_move_score = move_scores[i];
                best_move_index = i;
            }
        }

        const auto move = moves[best_move_index];
        moves[best_move_index] = moves[move_index];
        move_scores[best_move_index] = move_scores[move_index];

        board.makeMove(move);

        const auto child_score = -quiescence(board, parameters, pv_table, scratch, -beta, -alpha, ply + 1);
        if(child_score > best_score)
        {
            best_score = child_score;
            best_move = move;
            if (child_score > alpha)
            {
                alpha = child_score;
                if(child_score >= beta)
                {
                    board.unmakeMove(move);
                    break;
                }

                auto& this_ply = pv_table[ply];
                auto& next_ply = pv_table[ply + 1];
                this_ply.moves[0] = move;
                this_ply.length = next_ply.length + 1;
                for (int32_t nextPlyIndex = 0; nextPlyIndex < next_ply.length; nextPlyIndex++)
                {
                    this_ply.moves[nextPlyIndex + 1] = next_ply.moves[nextPlyIndex];
                }
            }
        }

        board.unmakeMove(move);
    }

    return best_score;
}

string cleanup_fen(const string& initial_fen)
{
    int space_count = 0;
    size_t pos = 0;
    for (size_t i = 0; i < initial_fen.size(); ++i) {
        if (initial_fen[i] == ' ') {
            ++space_count;
        }
        if (space_count == 4) {
            pos = i;
            break;
        }
    }
    if (space_count < 4)
    {
        cout << "Invalid FEN on line " << initial_fen << endl;
        throw std::runtime_error("Invalid FEN");
    }
    const auto clean_fen = initial_fen.substr(0, pos);
    return clean_fen;
}

chess::Board quiescence_root(const parameters_t& parameters, chess::Board board, vector<parameter_index_t>& scratch)
{
    pv_table_t pv_table {};
    auto score = quiescence(board, parameters, pv_table, scratch, -inf, inf, 0);
    if(board.sideToMove() == chess::Color::BLACK)
    {
        score = -score;
    }
    if constexpr (print_data_entries)
    {
        if (pv_table[0].length > 0)
        {
            cout << " PV:";
            for (int32_t pv_index = 0; pv_index < pv_table[0].length; pv_index++)
            {
                cout << " " << pv_table[0].moves[pv_index];
            }
        }
        cout << " QS: " << score;
    }

    for (int32_t pv_index = 0; pv_index < pv_table[0].length; pv_index++)
    {
        board.makeMove(pv_table[0].moves[pv_index]);
    }

    return board;
}

static void parse_fen(const bool side_to_move_wdl, const parameters_t& parameters, EntryBlock& block, const string& original_fen)
{
    if constexpr (print_data_entries)
    {
        cout << original_fen;
    }

    //string fen;
    const auto clean_fen = cleanup_fen(original_fen);
    chess::Board board = chess::Board(clean_fen);

    if constexpr (TuneEval::filter_in_check)
    {
        if (board.inCheck())
            return;
    }

    if constexpr (TuneEval::enable_qsearch)
    {
        vector<parameter_index_t> scratch;
        board = quiescence_root(parameters, board, scratch);
    }

    EvalResult eval_result;
    if constexpr (TuneEval::supports_external_chess_eval)
    {
        eval_result = TuneEval::get_external_eval_result(board);
    }
    else
    {
        auto fen = board.getFen();
        eval_result = TuneEval::get_fen_eval_result(fen);

    }

    if constexpr (print_eval)
    {
        std::cout << original_fen << ": " << TuneEval::NormalizeScore(eval_result.score) << std::endl;
    }


    Entry entry;
    //entry.white_to_move = get_fen_color_to_move(fen);
    entry.white_to_move = board.sideToMove() == chess::Color::WHITE;
#if TAPERED
    entry.endgame_scale = eval_result.endgame_scale;
#endif
    const bool original_white_to_move = get_fen_color_to_move(original_fen);
    //cout << (entry.white_to_move ? "w" : "b") << " ";
    entry.wdl = get_fen_wdl(original_fen, original_white_to_move, side_to_move_wdl);
    const auto index_start = block.indices.size();
    get_parameter_indices(eval_result, block.indices, entry, static_cast<int32_t>(parameters.size()));
#if TAPERED
    entry.phase = get_phase(board);
#endif
    entry.additional_score = 0;
    if constexpr (TuneEval::includes_additional_score)
    {
        const tune_t score = linear_eval(entry, block.indices.data() + index_start, parameters);
        if constexpr (print_data_entries)
        {
            cout << " Eval: " << score << endl;
        }
        entry.additional_score = eval_result.score - score;
    }

    block.entries.push_back(entry);
}

static vector<string> read_fens(ifstream& file, const int64_t limit)
{
    vector<string> fens;
    fens.reserve(limit);

    string fen;
    while (static_cast<int64_t>(fens.size()) < limit && getline(file, fen))
    {
        if (!fen.empty() && fen.back() == '\r')
        {
            fen.pop_back();
        }
        if (!fen.empty())
        {
            fens.push_back(fen);
        }
    }

    return fens;
}

static void parse_fens(ThreadPool& thread_pool, const DataSource& source, const vector<string>& fens, const parameters_t& parameters, vector<EntryBlock>& blocks)
{
    const auto first_block = blocks.size();
    blocks.resize(first_block + (fens.size() + block_size - 1) / block_size);

    for (size_t start = 0; start < fens.size(); start += block_size)
    {
        auto& block = blocks[first_block + start / block_size];
        const auto end = min(start + block_size, fens.size());
        const auto side_to_move_wdl = source.side_to_move_wdl;

        thread_pool.enqueue([&block, &fens, &parameters, start, end, side_to_move_wdl]()
        {
            block.entries.reserve(end - start);
            for (size_t i = start; i < end; i++)
            {
                parse_fen(side_to_move_wdl, parameters, block, fens[i]);
            }
            block.indices.shrink_to_fit();
        });
    }
}

static void load_fens(ThreadPool& thread_pool, const DataSource& source, const parameters_t& parameters, const high_resolution_clock::time_point start, vector<EntryBlock>& blocks)
{
    cout << "Loading " << source.path;
    if (source.position_limit > 0)
    {
        cout << " (" << source.position_limit << " positions)";
    }
    cout << "..." << endl;

    vector<char> buffer(read_buffer_size);
    ifstream file;
    file.rdbuf()->pubsetbuf(buffer.data(), buffer.size());
    file.open(source.path);
    if (!file)
    {
        cout << "Failed to open " << source.path << endl;
        throw runtime_error("Failed to open data source");
    }

    const auto limit = source.position_limit > 0 ? source.position_limit : std::numeric_limits<int64_t>::max();
    int64_t count = 0;
    vector<string> fens;
    do
    {
        // Read while the previous ones are being parsed
        auto next_fens = read_fens(file, min<int64_t>(limit - count, load_size));
        thread_pool.wait_for_completion();
        if (file.bad())
        {
            cout << "Failed to read " << source.path << endl;
            throw runtime_error("Failed to read data source");
        }

        fens = std::move(next_fens);
        parse_fens(thread_pool, source, fens, parameters, blocks);
        count += fens.size();
    } while (!fens.empty());

    print_elapsed(start);
    std::cout << "Loaded " << count << " positions from " << source.path << endl;
    if (source.position_limit > 0 && count < source.position_limit)
    {
        std::cout << "WARNING: fewer positions than its limit, " << source.position_limit << endl;
    }
}

static tune_t sigmoid(const tune_t K, const tune_t eval)
{
    return static_cast<tune_t>(1) / (static_cast<tune_t>(1) + exp(-K * eval / static_cast<tune_t>(400)));
}

static tune_t get_average_error(ThreadPool& thread_pool, const vector<EntryBlock>& blocks, const parameters_t& parameters, tune_t K)
{
    array<tune_t, thread_count> thread_errors{};
    for(int thread_id = 0; thread_id < thread_count; thread_id++)
    {
        thread_pool.enqueue([thread_id, &thread_errors, &blocks, &parameters, K]()
        {
            const auto start = static_cast<size_t>(thread_id) * blocks.size() / thread_count;
            const auto end = static_cast<size_t>(thread_id + 1) * blocks.size() / thread_count;
            tune_t error = 0;
            for (size_t i = start; i < end; i++)
            {
                const auto* indices = blocks[i].indices.data();
                for (const auto& entry : blocks[i].entries)
                {
                    const auto eval = linear_eval(entry, indices, parameters);
                    const auto sig = sigmoid(K, eval);
                    const auto diff = entry.wdl - sig;
                    const auto entry_error = diff * diff;
                    error += entry_error;
                    indices += get_index_count(entry);
                }
            }
            thread_errors[thread_id] = error;
        });
    }

    thread_pool.wait_for_completion();

    tune_t total_error = 0;
    for (int thread_id = 0; thread_id < thread_count; thread_id++)
    {
        total_error += thread_errors[thread_id];
    }

    const tune_t avg_error = total_error / static_cast<tune_t>(get_entry_count(blocks));
    return avg_error;
}

static tune_t find_optimal_k(ThreadPool& thread_pool, const vector<EntryBlock>& blocks, const parameters_t& parameters)
{
    constexpr tune_t rate = 10;
    constexpr tune_t delta = 1e-5;
    constexpr tune_t deviation_goal = 1e-6;
    tune_t K = 2.5;
    tune_t deviation = 1;

    while (fabs(deviation) > deviation_goal)
    {
        const tune_t up = get_average_error(thread_pool, blocks, parameters, K + delta);
        const tune_t down = get_average_error(thread_pool, blocks, parameters, K - delta);
        deviation = (up - down) / (2 * delta);
        cout << "Current K: " << K << ", up: " << up << ", down: " << down << ", deviation: " << deviation << endl;
        K -= deviation * rate;
    }

    return K;
}

// Returns the error of the entry
static tune_t eval_and_update_gradient(parameters_t& gradient, const Entry& entry, const parameter_index_t* indices, const parameters_t& params, tune_t K) {

    // First pass: compute linear eval
    array<tune_t, 2> king_danger;
    const tune_t score = linear_eval(entry, indices, params, king_danger);

    // Sigmoid + derivative
    const tune_t sig = sigmoid(K, score);
    const tune_t diff = entry.wdl - sig;
    const tune_t res = diff * sig * (1 - sig);

    // Second pass: accumulate gradient (indices still in L1)
    const auto* black_indices = indices + entry.white_count;
    const auto* end = black_indices + entry.black_count;

#if TAPERED
    const auto mg_base = res * (entry.phase / static_cast<tune_t>(24));
    const auto eg_base = (res - mg_base) * entry.endgame_scale;

    for (const auto* index = indices; index < black_indices; index++)
    {
        gradient[*index][static_cast<int32_t>(PhaseStages::Midgame)] += mg_base;
        gradient[*index][static_cast<int32_t>(PhaseStages::Endgame)] += eg_base;
    }
    for (const auto* index = black_indices; index < end; index++)
    {
        gradient[*index][static_cast<int32_t>(PhaseStages::Midgame)] -= mg_base;
        gradient[*index][static_cast<int32_t>(PhaseStages::Endgame)] -= eg_base;
    }

    const auto* king_danger_indices = end;
    const auto first_index = king_danger_index<TuneEval>();
    for (size_t side = 0; side < king_danger.size(); side++)
    {
        const auto king_danger_base = (side == 0 ? mg_base : -mg_base) * king_danger_derivative<TuneEval>(king_danger[side]);

        for (uint8_t i = 0; i < entry.king_danger_count[side]; i++)
        {
            const auto packed = king_danger_indices[i];
            gradient[first_index + unpack_index(packed)][static_cast<int32_t>(PhaseStages::Midgame)] += king_danger_base * unpack_count(packed);
        }

        king_danger_indices += entry.king_danger_count[side];
    }
#else
    for (const auto* index = indices; index < black_indices; index++)
    {
        gradient[*index] += res;
    }
    for (const auto* index = black_indices; index < end; index++)
    {
        gradient[*index] -= res;
    }
#endif

    return diff * diff;
}

// Each thread calls action(thread sums, entry, indices) for its share of the entries. Then, the sums of all the threads are added to sums.
// Returns the total of what action returns
template<typename Action>
static tune_t accumulate_entries(ThreadPool& thread_pool, parameters_t& sums, array<parameters_t, thread_count>& thread_sums, const vector<EntryBlock>& blocks, const Action& action)
{
    array<tune_t, thread_count> thread_totals{};
    for(int thread_id = 0; thread_id < thread_count; thread_id++)
    {
        thread_pool.enqueue([thread_id, &thread_totals, &thread_sums, &blocks, &action]()
        {
            const auto start = static_cast<size_t>(thread_id) * blocks.size() / thread_count;
            const auto end = static_cast<size_t>(thread_id + 1) * blocks.size() / thread_count;
            auto& local_sums = thread_sums[thread_id];
#if TAPERED
            std::fill(local_sums.begin(), local_sums.end(), pair_t{});
#else
            std::fill(local_sums.begin(), local_sums.end(), static_cast<tune_t>(0));
#endif
            tune_t total = 0;
            for (size_t i = start; i < end; i++)
            {
                const auto* indices = blocks[i].indices.data();
                for (const auto& entry : blocks[i].entries)
                {
                    total += action(local_sums, entry, indices);
                    indices += get_index_count(entry);
                }
            }
            thread_totals[thread_id] = total;
        });
    }

    thread_pool.wait_for_completion();

    for (int thread_id = 0; thread_id < thread_count; thread_id++)
    {
        for(size_t parameter_index = 0; parameter_index < sums.size(); parameter_index++)
        {
#if TAPERED
            sums[parameter_index][static_cast<int32_t>(PhaseStages::Midgame)] += thread_sums[thread_id][parameter_index][static_cast<int32_t>(PhaseStages::Midgame)];
            sums[parameter_index][static_cast<int32_t>(PhaseStages::Endgame)] += thread_sums[thread_id][parameter_index][static_cast<int32_t>(PhaseStages::Endgame)];
#else
            sums[parameter_index] += thread_sums[thread_id][parameter_index];
#endif
        }
    }

    return std::accumulate(thread_totals.begin(), thread_totals.end(), static_cast<tune_t>(0));
}

// Returns the sum of the errors
static tune_t compute_gradient(ThreadPool& thread_pool, parameters_t& gradient, array<parameters_t, thread_count>& thread_gradients, const vector<EntryBlock>& blocks, const parameters_t& params, tune_t K)
{
    return accumulate_entries(thread_pool, gradient, thread_gradients, blocks, [&params, K](parameters_t& local_gradient, const Entry& entry, const parameter_index_t* indices)
    {
        return eval_and_update_gradient(local_gradient, entry, indices, params, K);
    });
}

// Optional per-engine quantization clamp. An engine that stores eval terms in a
// narrow integer type can define quantized_parameter_start / quantized_min /
// quantized_max; the tuner then projects those parameters back into range after
// every update so the remaining terms tune around the representable values.
// Engines that do not define these members are left completely unclamped.
template <class T> constexpr int32_t quantized_start()
{
    if constexpr (requires { T::quantized_parameter_start; }) return T::quantized_parameter_start;
    else return std::numeric_limits<int32_t>::max();
}
template <class T> constexpr tune_t quantized_lo()
{
    if constexpr (requires { T::quantized_min; }) return static_cast<tune_t>(T::quantized_min);
    else return -std::numeric_limits<tune_t>::infinity();
}
template <class T> constexpr tune_t quantized_hi()
{
    if constexpr (requires { T::quantized_max; }) return static_cast<tune_t>(T::quantized_max);
    else return std::numeric_limits<tune_t>::infinity();
}

#if TAPERED
static tune_t dot(const parameters_t& a, const parameters_t& b)
{
    tune_t sum = 0;
    for (size_t i = 0; i < a.size(); i++)
    {
        sum += a[i][0] * b[i][0] + a[i][1] * b[i][1];
    }
    return sum;
}

static void add_scaled(parameters_t& a, const parameters_t& b, const tune_t scale)
{
    for (size_t i = 0; i < a.size(); i++)
    {
        a[i][0] += b[i][0] * scale;
        a[i][1] += b[i][1] * scale;
    }
}

// Penalty for the values that differ from what the rest of their table suggests: the sum of the averages of their row and column,
// or the previous value in a list. Adds its derivative to the gradient
static tune_t add_shrinkage(const vector<ParameterTable>& tables, const parameters_t& parameters, parameters_t& gradient, const tune_t strength)
{
    tune_t penalty = 0;
    for (const auto& table : tables)
    {
        const auto cell_count = table.rows * table.columns;
        for (int stage = 0; stage < 2; stage++)
        {
            if (table.rows == 1)
            {
                for (int i = table.start + 1; i < table.start + cell_count; i++)
                {
                    const auto deviation = parameters[i][stage] - parameters[i - 1][stage];
                    penalty += strength / 2 * deviation * deviation;
                    gradient[i][stage] += strength * deviation;
                    gradient[i - 1][stage] -= strength * deviation;
                }
                continue;
            }

            vector<tune_t> row_averages(table.rows);
            vector<tune_t> column_averages(table.columns);
            tune_t average = 0;
            for (int i = 0; i < cell_count; i++)
            {
                const auto value = parameters[table.start + i][stage];
                row_averages[i / table.columns] += value / table.columns;
                column_averages[i % table.columns] += value / table.rows;
                average += value / cell_count;
            }

            for (int i = 0; i < cell_count; i++)
            {
                const auto expected = row_averages[i / table.columns] + column_averages[i % table.columns] - average;
                const auto deviation = parameters[table.start + i][stage] - expected;
                penalty += strength / 2 * deviation * deviation;
                gradient[table.start + i][stage] += strength * deviation;
            }
        }
    }
    return penalty;
}

// Minimizes half of the average error, plus the shrinkage. Each iteration estimates the curvature from the previous steps,
// so it needs far fewer passes over the data than Adam. Only the first tuned_parameter_count parameters change
static void run_lbfgs(ThreadPool& thread_pool, const vector<EntryBlock>& blocks, parameters_t& parameters, const int32_t tuned_parameter_count, const tune_t K, const high_resolution_clock::time_point start)
{
    constexpr size_t history_size = 20;
    constexpr int32_t print_interval = 50;
    constexpr tune_t min_improvement = 1e-6; // Of the error, between prints

    array<parameters_t, thread_count> thread_sums;
    thread_sums.fill(parameters_t(parameters.size()));

    // The noise of a value depends on the error of the positions. The more noise compared to what it's expected to deviate, the stronger the pull
    constexpr tune_t average_error = 0.07;
    constexpr tune_t deviation = TuneEval::expected_deviation;
    const auto entry_count = get_entry_count(blocks);
    const auto shrinkage = deviation > 0 ? average_error / (deviation * deviation * entry_count) : 0;
    const auto tables = TuneEval::get_related_values();

    const auto evaluate = [&](const parameters_t& values, parameters_t& gradient)
    {
        parameters_t sums(values.size(), pair_t{});
        const auto error = compute_gradient(thread_pool, sums, thread_sums, blocks, values, K) / entry_count;
        gradient.assign(values.size(), pair_t{});
        add_scaled(gradient, sums, -K / 400 / entry_count);
        const auto penalty = add_shrinkage(tables, values, gradient, shrinkage);
        std::fill(gradient.begin() + tuned_parameter_count, gradient.end(), pair_t{});
        return error / 2 + penalty;
    };

    // Rough curvature of each parameter, depending on how much it's used: without it, the common ones would hold back the rest
    parameters_t curvature(parameters.size(), pair_t{});
    accumulate_entries(thread_pool, curvature, thread_sums, blocks, [&parameters](parameters_t& local_curvature, const Entry& entry, const parameter_index_t* indices)
    {
        constexpr tune_t average_slope = 0.2; // sigmoid * (1 - sigmoid)
        const auto midgame = average_slope * entry.phase / 24;
        const auto endgame = average_slope * entry.endgame_scale * (24 - entry.phase) / 24;
        for (int i = 0; i < entry.white_count + entry.black_count; i++)
        {
            local_curvature[indices[i]][0] += midgame * midgame;
            local_curvature[indices[i]][1] += endgame * endgame;
        }

        const auto* king_danger_indices = indices + entry.white_count + entry.black_count;
        array<tune_t, 2> king_danger;
        king_danger_eval(entry, king_danger_indices, parameters, king_danger);
        for (size_t side = 0; side < king_danger.size(); side++)
        {
            const auto slope = midgame * king_danger_derivative<TuneEval>(king_danger[side]);
            for (uint8_t i = 0; i < entry.king_danger_count[side]; i++)
            {
                const auto change = slope * unpack_count(king_danger_indices[i]);
                local_curvature[king_danger_index<TuneEval>() + unpack_index(king_danger_indices[i])][0] += change * change;
            }
            king_danger_indices += entry.king_danger_count[side];
        }
        return 0;
    });
    const auto curvature_scale = K / 400 * K / 400 / entry_count;
    for (auto& pair : curvature)
    {
        pair = { (pair[0] + 0.1) * curvature_scale, (pair[1] + 0.1) * curvature_scale }; // The constant is for the ones that are never used
    }
    for (const auto& table : tables)
    {
        for (int i = table.start; i < table.start + table.rows * table.columns; i++)
        {
            curvature[i][0] += shrinkage;
            curvature[i][1] += shrinkage;
        }
    }

    struct Step
    {
        parameters_t parameter_change;
        parameters_t gradient_change;
        tune_t product;
    };
    deque<Step> history;

    parameters_t gradient;
    auto objective = evaluate(parameters, gradient);
    auto last_printed = objective;
    for (int32_t iteration = 1; iteration <= TuneEval::lbfgs_max_iterations; iteration++)
    {
        // Direction = inverse of the estimated curvature * gradient
        auto direction = gradient;
        vector<tune_t> factors(history.size());
        for (size_t i = history.size(); i-- > 0;)
        {
            factors[i] = dot(history[i].parameter_change, direction) / history[i].product;
            add_scaled(direction, history[i].gradient_change, -factors[i]);
        }

        const auto divide_by_curvature = [&](parameters_t& values)
        {
            for (size_t i = 0; i < values.size(); i++)
            {
                values[i][0] /= curvature[i][0];
                values[i][1] /= curvature[i][1];
            }
        };
        divide_by_curvature(direction);
        if (!history.empty())
        {
            auto scaled_change = history.back().gradient_change;
            divide_by_curvature(scaled_change);
            const auto scale = history.back().product / dot(history.back().gradient_change, scaled_change);
            add_scaled(direction, direction, scale - 1);
        }

        for (size_t i = 0; i < history.size(); i++)
        {
            const auto factor = dot(history[i].gradient_change, direction) / history[i].product;
            add_scaled(direction, history[i].parameter_change, factors[i] - factor);
        }

        // A full step almost always works. If it doesn't, try shorter ones
        const auto slope = dot(gradient, direction);
        parameters_t next_parameters;
        parameters_t next_gradient;
        tune_t next_objective;
        for (tune_t step = history.empty() ? 0.1 : 1; step > 1e-4; step /= 2)
        {
            next_parameters = parameters;
            add_scaled(next_parameters, direction, -step);
            next_objective = evaluate(next_parameters, next_gradient);
            if (next_objective < objective - 1e-4 * step * slope)
            {
                break;
            }
        }
        if (!(next_objective < objective))
        {
            break;
        }

        Step last_step{ next_parameters, next_gradient, 0 };
        add_scaled(last_step.parameter_change, parameters, -1);
        add_scaled(last_step.gradient_change, gradient, -1);
        last_step.product = dot(last_step.parameter_change, last_step.gradient_change);
        if (last_step.product > 0)
        {
            history.push_back(std::move(last_step));
            if (history.size() > history_size)
            {
                history.pop_front();
            }
        }

        parameters = std::move(next_parameters);
        gradient = std::move(next_gradient);
        objective = next_objective;

        if (iteration % print_interval == 0)
        {
            print_elapsed(start);
            cout << "Iteration " << iteration << ", error " << get_average_error(thread_pool, blocks, parameters, K) << ", with shrinkage " << 2 * objective << endl;
            if (2 * (last_printed - objective) < min_improvement)
            {
                break;
            }
            last_printed = objective;
        }
    }

    cout << "Final error " << get_average_error(thread_pool, blocks, parameters, K) << endl;
}
#endif

void Tuner::run(const std::vector<DataSource>& sources)
{
    cout << "Starting tuning" << endl << endl;
    const auto start = high_resolution_clock::now();

    cout << "Starting thread pool..." << endl;
    ThreadPool thread_pool;
    thread_pool.start(print_eval ? 1 : thread_count); // One thread keeps the evals in the order of the file

    cout << "Getting initial parameters..." << endl;
    auto parameters = TuneEval::get_initial_parameters();
    cout << "Got " << parameters.size() << " parameters" << endl;
    if (parameters.size() > static_cast<size_t>(std::numeric_limits<parameter_index_t>::max()) + 1)
    {
        throw runtime_error("Parameter count exceeds the limit of parameter_index_t");
    }

    if constexpr (!print_eval)
    {
        cout << "Initial parameters:" << endl;
        TuneEval::print_parameters(parameters, true);
    }

    vector<EntryBlock> blocks;

    // Debug entry
    //auto& debug_block = blocks.emplace_back();
    //parse_fen(false, parameters, debug_block, "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQK1NR w KQkq - 0 1; 1.0");
    //cout << "Debug entry eval: " << linear_eval(debug_block.entries.back(), debug_block.indices.data(), parameters) << endl;

    for (const auto& source : sources)
    {
        load_fens(thread_pool, source, parameters, start, blocks);
    }
    cout << "Data loading complete" << endl << endl;

    print_statistics(parameters, blocks);

    if constexpr (print_eval)
    {
        return;
    }

    if constexpr (TuneEval::retune_from_zero)
    {
        for (auto& parameter : span(parameters).first(linear_parameter_count<TuneEval>(parameters.size())))
        {
#if TAPERED
            parameter[static_cast<int>(PhaseStages::Midgame)] = static_cast<tune_t>(0);
            parameter[static_cast<int>(PhaseStages::Endgame)] = static_cast<tune_t>(0);
#else
            parameter = static_cast<tune_t>(0);
#endif
        }
    }

    cout << "Initial parameters:" << endl;
    TuneEval::print_parameters(parameters, true);

    tune_t K;
    if constexpr (TuneEval::preferred_k <= 0)
    {
        cout << "Finding optimal K..." << endl;
        K = find_optimal_k(thread_pool, blocks, parameters);
    }
    else
    {
        cout << "Using predefined K = " << TuneEval::preferred_k <<  endl;
        K = TuneEval::preferred_k;
    }
    cout << "K = " << K << endl;

    const auto avg_error = get_average_error(thread_pool, blocks, parameters, K);
    cout << "Initial error = " << avg_error << endl;

#if TAPERED
    if constexpr (TuneEval::lbfgs_max_iterations > 0)
    {
        const auto parameter_count = static_cast<int32_t>(parameters.size());
        const auto linear_count = linear_parameter_count<TuneEval>(parameter_count);
        if (TuneEval::retune_from_zero && linear_count < parameter_count)
        {
            // While the rest are 0 the king danger weights make up for them, and they can get stuck there
            cout << "Tuning everything except king danger..." << endl;
            run_lbfgs(thread_pool, blocks, parameters, linear_count, K, start);
            cout << "Tuning everything..." << endl;
        }
        run_lbfgs(thread_pool, blocks, parameters, parameter_count, K, start);
        TuneEval::print_parameters(parameters, false, true);
        thread_pool.stop();
        return;
    }
#endif

    const auto entry_count = get_entry_count(blocks);
    const auto loop_start = high_resolution_clock::now();
    tune_t learning_rate = TuneEval::initial_learning_rate;
    int32_t max_tune_epoch = TuneEval::max_epoch;

    // Pre-allocate all gradient storage once
#if TAPERED
    parameters_t momentum(parameters.size(), pair_t{});
    parameters_t velocity(parameters.size(), pair_t{});
    parameters_t gradient(parameters.size(), pair_t{});
    array<parameters_t, thread_count> thread_gradients;
    for (auto& tg : thread_gradients) tg = parameters_t(parameters.size(), pair_t{});
#else
    parameters_t momentum(parameters.size(), 0);
    parameters_t velocity(parameters.size(), 0);
    parameters_t gradient(parameters.size(), 0);
    array<parameters_t, thread_count> thread_gradients;
    for (auto& tg : thread_gradients) tg = parameters_t(parameters.size(), 0);
#endif

    constexpr tune_t beta1 = 0.9;
    constexpr tune_t beta2 = 0.999;
    tune_t beta1_power = 1.0;
    tune_t beta2_power = 1.0;

    for (int32_t epoch = 1; epoch < max_tune_epoch; epoch++)
    {
        // Zero gradient without reallocating
#if TAPERED
        std::fill(gradient.begin(), gradient.end(), pair_t{});
#else
        std::fill(gradient.begin(), gradient.end(), static_cast<tune_t>(0));
#endif

        compute_gradient(thread_pool, gradient, thread_gradients, blocks, parameters, K);

        beta1_power *= beta1;
        beta2_power *= beta2;
        tune_t bias_correction1 = 1;
        tune_t bias_correction2 = 1;
        if constexpr (TuneEval::adam_bias_correction)
        {
            bias_correction1 = 1 - beta1_power;
            bias_correction2 = 1 - beta2_power;
        }

        const auto tuned_parameter_count = epoch < king_danger_start_epoch<TuneEval>()
            ? linear_parameter_count<TuneEval>(parameters.size())
            : static_cast<int32_t>(parameters.size());

        for (int parameter_index = 0; parameter_index < tuned_parameter_count; parameter_index++) {
#if TAPERED
            for(int phase_stage = 0; phase_stage < 2; phase_stage++)
            {
                const tune_t grad = -K / static_cast<tune_t>(400) * gradient[parameter_index][phase_stage] / static_cast<tune_t>(entry_count);
                momentum[parameter_index][phase_stage] = beta1 * momentum[parameter_index][phase_stage] + (1 - beta1) * grad;
                velocity[parameter_index][phase_stage] = beta2 * velocity[parameter_index][phase_stage] + (1 - beta2) * grad * grad;
                const tune_t corrected_momentum = momentum[parameter_index][phase_stage] / bias_correction1;
                const tune_t corrected_velocity = velocity[parameter_index][phase_stage] / bias_correction2;
                parameters[parameter_index][phase_stage] -= learning_rate * corrected_momentum / (static_cast<tune_t>(1e-8) + sqrt(corrected_velocity));

                // Projected gradient descent: keep int8-stored terms within the
                // engine's representable range so the other parameters tune
                // around the clamped value instead of an unstorable optimum.
                if (parameter_index >= quantized_start<TuneEval>())
                {
                    parameters[parameter_index][phase_stage] = std::clamp(
                        parameters[parameter_index][phase_stage], quantized_lo<TuneEval>(), quantized_hi<TuneEval>());
                }
            }
#else
            const tune_t grad = -K / 400.0 * gradient[parameter_index] / static_cast<tune_t>(entry_count);
            momentum[parameter_index] = beta1 * momentum[parameter_index] + (1 - beta1) * grad;
            velocity[parameter_index] = beta2 * velocity[parameter_index] + (1 - beta2) * grad * grad;
            const tune_t corrected_momentum = momentum[parameter_index] / bias_correction1;
            const tune_t corrected_velocity = velocity[parameter_index] / bias_correction2;
            parameters[parameter_index] -= learning_rate * corrected_momentum / (1e-8 + sqrt(corrected_velocity));
#endif

        }

        if (epoch % 100 == 0)
        {
            const auto elapsed_ms = duration_cast<milliseconds>(high_resolution_clock::now() - loop_start).count();
            const auto epochs_per_second = epoch * 1000.0 / elapsed_ms;
            const tune_t error = get_average_error(thread_pool, blocks, parameters, K);
            print_elapsed(start);
            cout << "🔽 Epoch " << epoch << " (" << epochs_per_second << " eps), error " << error << ", LR " << learning_rate << "\n"
                 << endl;

            if(epoch % print_step_interval == 0)
            {
                if constexpr (complete_step_output)
                {
                    TuneEval::print_parameters(parameters);
                }
                else
                {
                    TuneEval::print_step_parameters(parameters);
                }
                cout << "🔼 Epoch " << epoch << " (" << epochs_per_second << " eps), error " << error << ", LR " << learning_rate << "\n"
                     << endl;
                cout << "---------------------------------------------------------------------------------------" << endl;
            }
        }

        if(epoch % TuneEval::learning_rate_drop_interval == 0)
        {
            learning_rate *= TuneEval::learning_rate_drop_ratio;
        }
    }

    TuneEval::print_parameters(parameters, false, true);

    thread_pool.stop();
}