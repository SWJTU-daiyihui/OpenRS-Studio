#pragma once

/*
 * =========================================================================
 * OpenRS Studio — Band Arithmetic & Spectral Index Engine
 * =========================================================================
 * Module Responsibilities:
 *   Evaluates pixel-wise binary arithmetic (+, −, ×, ÷) and normalized
 *   difference spectral index expressions ((A − B) / (A + B), powering NDVI,
 *   NDWI, NDBI, etc.) over band-to-band or band-to-constant operands from a
 *   read-only source raster, writing a tiled, LZW-compressed Float32 GeoTIFF.
 *
 * Data Safety & Numerical Guarantees:
 *   - Source datasets are strictly read-only (GDAL_OF_READONLY); overwriting
 *     the source file or any existing output / sidecar (.aux.xml, .msk) is
 *     prevented before and after computation.
 *   - Band indices are 1-based (1 .. bandCount). At least one operand must
 *     reference a raster band, and constant operands must be finite numbers.
 *   - Invalid inputs (NaN / ±Inf / NoData / zero mask), zero or cancelled
 *     denominators, and Float32 overflows propagate cleanly to NaN NoData.
 *   - Outputs are written to a sibling UUID temporary GeoTIFF and atomically
 *     renamed upon completion; failures or cancellations leave zero residue.
 * =========================================================================
 */

#include <QString>
#include <functional>

// Supported pixel-wise binary operators.
enum class ArithmeticOperator {
    Add,            // Addition: left + right
    Subtract,       // Subtraction: left − right
    Multiply,       // Multiplication: left × right
    Divide,         // Division: left ÷ right (zero divisor -> NaN NoData)
    NormalizedDiff  // Normalized difference: (left − right) / (left + right)
};

// Source kind for an arithmetic operand.
enum class ArithmeticOperand {
    Band,     // 1-based band from the input raster
    Constant  // Finite scalar constant
};

// Shared configuration between GUI dialogs, CLI runners, and core evaluation.
struct ArithmeticOptions {
    ArithmeticOperator op = ArithmeticOperator::Add;
    ArithmeticOperand leftSource = ArithmeticOperand::Band;
    int leftBand = 1;
    double leftConstant = 0.0;
    ArithmeticOperand rightSource = ArithmeticOperand::Band;
    int rightBand = 2;
    double rightConstant = 1.0;
};

// Streams scanlines in double precision to evaluate options.op and commits a new single-band
// Float32 GeoTIFF preserving spatial reference, affine GeoTransform/GCPs, and expression metadata.
// If progress returns false, execution aborts immediately and temporary files are removed.
bool computeBandArithmetic(const QString& input, const QString& output,
                           const ArithmeticOptions& options, QString* summary, QString* error,
                           std::function<bool(double)> progress = {});

// Built-in synthetic regression self-test covering Add, Subtract, Multiply, Divide, and
// NormalizedDiff, NoData/mask propagation, zero-denominator protection, and atomic cleanup.
bool arithmeticSelfTest(QString* report = nullptr);
