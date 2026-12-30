# OpenRS Studio Sample GeoTIFF Suite / 示例遥感数据集

Lightweight, self-contained, and standard-compliant GeoTIFF sample rasters bundled with **OpenRS Studio** for immediate exploration, algorithm benchmarking, and UI smoke testing. All files are LZW-compressed (`PREDICTOR=2`), carry standard EPSG projected coordinate reference systems and affine geotransforms, and require **< 2 MB** total disk space.

随 **OpenRS Studio** 附带的轻量级标准 GeoTIFF 遥感示例数据集（LZW 无损压缩，总大小约 **1.83 MB**），内置完整的 EPSG 投影坐标系、仿射地理变换参数与波段中心波长元数据，开箱即可体验全部显示、增强、配准、全色锐化融合、特征提取、分类与双时相变化检测工作流。

---

## Dataset Summary / 数据集清单

| File / 文件名 | Dimensions / 尺寸 | Bands / 波段配置 | Data Type / 类型 | CRS & GSD / 空间参考与分辨率 | Recommended OpenRS Studio Modules / 推荐体验模块 |
| :--- | :---: | :--- | :---: | :--- | :--- |
| `multispectral_4band.tif` | `512 × 512` | 4 Bands: `B1` Blue (485 nm), `B2` Green (560 nm), `B3` Red (660 nm), `B4` NIR (830 nm) | `UInt16` (11-bit) | `EPSG:32613` (WGS 84 / UTM 13N), `2.8 m` | True/False-Color RGB Composite (`B3,B2,B1` / `B4,B3,B2`), Live Spectral Profile Curve, NDVI/NDWI Band Math, Contrast Stretch, Spatial & 2D-FFT Filtering, Otsu/Watershed Segmentation, Harris/Hough Feature Extraction, GLCM Texture, K-Means / ISODATA / GMM / Maximum Likelihood Classification |
| `fusion_ms.tif` | `128 × 128` | 4 Bands: `B1` Blue, `B2` Green, `B3` Red, `B4` NIR | `UInt16` (11-bit) | `EPSG:32613` (WGS 84 / UTM 13N), `2.8 m` | Low-resolution multispectral input for 1:4 Pansharpening (`Weighted`, `Brovey`, `IHS`, `PCA`, `Gram-Schmidt`, `NNDiffuse`) & Quantitative Fusion Evaluation (`CC`, `SAM`, `ERGAS`, `UIQI`, `Entropy`) |
| `fusion_pan.tif` | `512 × 512` | 1 Band: `B1` Panchromatic (450–900 nm) | `UInt16` (11-bit) | `EPSG:32613` (WGS 84 / UTM 13N), `0.7 m` | High-resolution panchromatic reference paired 1:4 with `fusion_ms.tif` (co-registered to identical UTM geographic bounds), plus high-detail Edge / Corner / Texture analysis |
| `change_t1.tif` | `256 × 256` | 4 Bands: `B1` Blue, `B2` Green, `B3` Red, `B4` NIR | `Byte` (`UInt8`) | `EPSG:32720` (WGS 84 / UTM 20S), `30.0 m` | Pre-event (`2000-07-15`) surface reflectance raster (`1 DN = 0.25%` reflectance) for Bi-Temporal Change Detection & Dual-Layer Swipe Split-View |
| `change_t2.tif` | `256 × 256` | 4 Bands: `B1` Blue, `B2` Green, `B3` Red, `B4` NIR | `Byte` (`UInt8`) | `EPSG:32720` (WGS 84 / UTM 20S), `30.0 m` | Post-event (`2006-07-16`) co-registered surface reflectance raster paired with `change_t1.tif` for Difference / Ratio / Change Vector Analysis (`CVA`) with Otsu thresholding and morphological filtering |

---

## Quick Tryout Recipes / 快速体验建议

1. **Multispectral Exploration & Spectral Indices / 多光谱浏览与光谱指数**
   - Load `multispectral_4band.tif`, switch display mode to **RGB** (`R=3, G=2, B=1` for natural color or `R=4, G=3, B=2` for CIR vegetation false color), hover over water, parks, and rooftops to inspect real-time reflectance curves in the **Spectral Profile** dock, and compute **NDVI** via `(B4 - B3) / (B4 + B3)`.
2. **1:4 Multi-Method Pansharpening & Swipe Comparison / 全色锐化融合与卷帘对比**
   - Pair `fusion_ms.tif` (`2.8 m`) with `fusion_pan.tif` (`0.7 m`), run **Gram-Schmidt** or **PCA** fusion, evaluate quantitative spectral/spatial fidelity (`SAM`, `ERGAS`, `UIQI`), and enable **Dual-Layer Swipe Split-View** against `fusion_pan.tif` or upsampled MS.
3. **Bi-Temporal Change Vector Analysis / 双时相变化向量分析 (CVA)**
   - Select `change_t1.tif` (`2000`) and `change_t2.tif` (`2006`) in the **Change Detection** module using **CVA + Otsu Thresholding** (`openRadius = 1`, `minimumPatchPixels = 30`) to extract newly cleared land parcels highlighted in red overlay.
