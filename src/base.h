#ifndef BASE_H
#define BASE_H

#include <algorithm>
#include <cstdint>
#include <array>
#include <vector>

using tune_t = double;

#if TAPERED
using pair_t = std::array<tune_t, 2>;
using parameters_t = std::vector<pair_t>;
#else
using parameters_t = std::vector<tune_t>;
#endif

using coefficients_t = std::vector<int16_t>;

// Consecutive parameters that make up a table, for instance king buckets x squares.
// One with a single row is a list where the order matters, for instance the mobility of a piece
struct ParameterTable
{
    int32_t start;
    int32_t rows;
    int32_t columns;
};

struct EvalResult
{
    coefficients_t coefficients;
    tune_t score;
    tune_t endgame_scale = 1;

    // Attacking side: (White, Black)
    std::array<coefficients_t, 2> king_danger_coefficients{};
};

#if TAPERED
enum class PhaseStages
{
    Midgame = 0,
    Endgame = 1
};

constexpr int32_t S(const int32_t mg, const int32_t eg)
{
    return static_cast<int32_t>(static_cast<uint32_t>(eg) << 16) + mg;
}

static constexpr int32_t mg_score(int32_t score)
{
    return static_cast<int16_t>(score);
}

static constexpr int32_t eg_score(int32_t score)
{
    return static_cast<int16_t>((score + 0x8000) >> 16);
}
#else
constexpr int32_t S(const int32_t mg, const int32_t eg)
{
    return (mg + eg)/2;
}
#endif

template<typename T>
void get_initial_parameter_single(parameters_t& parameters, const T& parameter)
{
#if TAPERED
    const auto mg = mg_score(static_cast<int32_t>(parameter));
    const auto eg = eg_score(static_cast<int32_t>(parameter));
    const pair_t pair = { mg, eg };
    parameters.push_back(pair);
#else
    parameters.push_back(static_cast<tune_t>(parameter));
#endif
}

template<typename T>
void get_initial_parameter_array(parameters_t& parameters, const T& parameter, const int size)
{
    for (int i = 0; i < size; i++)
    {
        get_initial_parameter_single(parameters, parameter[i]);
    }
}

template<typename T>
void get_initial_parameter_array_2d(parameters_t& parameters, const T& parameter, const int size1, const int size2)
{
    for (int i = 0; i < size1; i++)
    {
        get_initial_parameter_array(parameters, parameter[i], size2);
    }
}


template<typename T>
void get_coefficient_single(coefficients_t& coefficients, const T& trace)
{
    coefficients.push_back(static_cast<int16_t>(trace[0] - trace[1]));
}

template<typename T>
void get_coefficient_array(coefficients_t& coefficients, const T& trace, const int size)
{
    for (int i = 0; i < size; i++)
    {
        get_coefficient_single(coefficients, trace[i]);
    }
}

template<typename T>
void get_coefficient_array_2d(coefficients_t& coefficients, const T& trace, const int size1, const int size2)
{
    for (int i = 0; i < size1; i++)
    {
        get_coefficient_array(coefficients, trace[i], size2);
    }
}

template<typename Action>
void for_each_coefficient(const coefficients_t& coefficients, Action action)
{
    constexpr size_t group_size = 32;
    for (size_t start = 0; start < coefficients.size(); start += group_size)
    {
        const auto end = std::min(start + group_size, coefficients.size());

        int16_t any = 0;
        for (size_t i = start; i < end; i++)
        {
            any |= coefficients[i];
        }
        if (any == 0)
        {
            continue;
        }

        for (size_t i = start; i < end; i++)
        {
            if (coefficients[i] != 0)
            {
                action(i, coefficients[i]);
            }
        }
    }
}

#endif // !BASE_H