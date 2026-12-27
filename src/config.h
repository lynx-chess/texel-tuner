#ifndef CONFIG_H
#define CONFIG_H 1

#include <cstddef>
#include <cstdint>
#include "engines/lynx.hpp"

//using TuneEval = Toy::ToyEval;
//using TuneEval = Toy::ToyEvalTapered;
//using TuneEval = Fourku::FourkuEval;
using TuneEval = Lynx;
constexpr int32_t thread_count = 32;
constexpr bool print_data_entries = false;
constexpr bool print_eval = false;
constexpr bool complete_step_output = true;
constexpr int32_t print_step_interval = 10000;
constexpr size_t block_size = 4096;
// 28 KB. Over 32 KB, reading from Windows fs from WSL can fail
constexpr size_t read_buffer_size = 28 * 1024;

#endif // !CONFIG_H
