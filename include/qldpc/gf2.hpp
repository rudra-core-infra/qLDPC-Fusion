#pragma once

#include "qldpc/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace qldpc {

struct BinaryMatrix;

// Compact bitset-packed GF(2) linear algebra utilities used at initialization time
// (computing canonical logical operators Lx, Lz for BB codes and verifying rank/orthogonality).
namespace gf2 {

// Computes the GF(2) rank of a row-major BinaryMatrix.
std::size_t rank(const BinaryMatrix& m);

// Computes a row-basis for the right nullspace ker(H) = { x in F2^n : H * x = 0 }.
BinaryMatrix nullspace(const BinaryMatrix& h);

// Inverts a square k x k binary matrix over F2. Returns false if singular.
bool invert_square(const BinaryMatrix& mat, BinaryMatrix& inv_out);

// Computes exact matrix product C = A * B^T (mod 2).
BinaryMatrix mul_transpose(const BinaryMatrix& a, const BinaryMatrix& b);

// Computes exact matrix product C = A * B (mod 2).
BinaryMatrix mul(const BinaryMatrix& a, const BinaryMatrix& b);

// Computes exact canonical symplectic logical operator pair (Lx, Lz) for a CSS code (Hx, Hz):
//   - Lx * Hz^T == 0 (mod 2)
//   - Lz * Hx^T == 0 (mod 2)
//   - Lx * Lz^T == I_k (mod 2)
//   - Every row of Lx is independent modulo rowspace(Hx), and Lz modulo rowspace(Hz).
void compute_css_logicals(const BinaryMatrix& hx,
                          const BinaryMatrix& hz,
                          BinaryMatrix& lx_out,
                          BinaryMatrix& lz_out);

} // namespace gf2

} // namespace qldpc
