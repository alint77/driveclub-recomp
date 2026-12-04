// Command-line front end for tools/unlock_linux.cpp: builds the "unlock every car and bike" data files into OUT_DIR,
// which the runtime serves as an extra --mods folder. Build: clang++ -O2 -std=c++20 -Itools tools/unlock_cli_linux.cpp
// tools/unlock_linux.cpp -o dc_unlock. Usage: dc_unlock UPDATE_DIR BASE_DIR OUT_DIR
#include <cstdio>
#include "unlock_linux.h"
int main(int argc, char** argv) {
  if (argc != 4) { std::fprintf(stderr, "usage: %s UPDATE_DIR BASE_DIR OUT_DIR\n", argv[0]); return 2; }
  const std::string problem = BuildUnlockFiles(argv[1], argv[2], argv[3], true);
  if (!problem.empty()) { std::fprintf(stderr, "unlock: %s\n", problem.c_str()); return 1; }
  std::printf("unlock: all cars and bikes -> %s\n", argv[3]);
  return 0;
}
