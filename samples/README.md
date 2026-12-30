# OpenRS Studio v2.0 Sample Dataset, ONNX AI Model & JSON Pipelines / 示例数据、ONNX 模型与批处理流水线

Lightweight, self-contained, and standard-compliant GeoTIFF rasters, pre-trained 4-band ONNX semantic segmentation model, and declarative JSON processing workflows bundled with **OpenRS Studio v2.0**. All files carry standard EPSG projected CRS metadata, use lossless LZW compression, and require **< 2.1 MB** total disk space.

随 **OpenRS Studio v2.0** 附带的轻量级标准 GeoTIFF 遥感示例数据集、四波段多光谱语义分割 ONNX 深度学习模型及声明式 JSON 自动化批处理流水线（总大小约 **1.95 MB**），开箱即可体验多光谱可视化、全色锐化融合、双时相变化检测、C++ ONNX Runtime 重叠滑窗汉宁羽化推理、OGR 图斑矢量化与出版级专题制图全链路功能。

---

## 1. Sample GeoTIFF Rasters / 遥感栅格数据集

| File / 文件名 | Dimensions / 尺寸 | Bands / 波段配置 | Data Type / 类型 | CRS & GSD / 空间参考与分辨率 | Recommended OpenRS Studio Modules / 推荐体验模块 |
| :--- | :---: | :--- | :---: | :--- | :--- |
| `multispectral_4band.tif` | `512 × 512` | 4 Bands: `B1` Blue (485 nm), `B2` Green (560 nm), `B3` Red (660 nm), `B4` NIR (830 nm) | `UInt16` (11-bit) | `EPSG:32613` (WGS 84 / UTM 13N), `2.8 m` | ONNX Runtime Overlap-Tile AI Land-Cover Segmentation, OGR Polygon Vectorization & Area Analytics, Publication Cartographic Composer, Live Spectral Profile, NDVI/NDWI Band Math, Stretch & 2D-FFT Filtering, Otsu/Watershed, Harris/Hough, GLCM Texture, K-Means / ISODATA / GMM / MLC |
| `fusion_ms.tif` | `128 × 128` | 4 Bands: `B1` Blue, `B2` Green, `B3` Red, `B4` NIR | `UInt16` (11-bit) | `EPSG:32613` (WGS 84 / UTM 13N), `2.8 m` | Low-resolution multispectral input for 1:4 Pansharpening (`Weighted`, `Brovey`, `IHS`, `PCA`, `Gram-Schmidt`, `NNDiffuse`) & Quantitative Fusion Evaluation (`CC`, `SAM`, `ERGAS`, `UIQI`, `Entropy`) |
| `fusion_pan.tif` | `512 × 512` | 1 Band: `B1` Panchromatic (450–900 nm) | `UInt16` (11-bit) | `EPSG:32613` (WGS 84 / UTM 13N), `0.7 m` | High-resolution panchromatic reference paired 1:4 with `fusion_ms.tif` (co-registered to identical UTM geographic bounds), plus high-detail Edge / Corner / Texture analysis |
| `change_t1.tif` | `256 × 256` | 4 Bands: `B1` Blue, `B2` Green, `B3` Red, `B4` NIR | `Byte` (`UInt8`) | `EPSG:32720` (WGS 84 / UTM 20S), `30.0 m` | Pre-event (`2000-07-15`) surface reflectance raster (`1 DN = 0.25%` reflectance) for Bi-Temporal Change Detection & Dual-Layer Swipe Split-View |
| `change_t2.tif` | `256 × 256` | 4 Bands: `B1` Blue, `B2` Green, `B3` Red, `B4` NIR | `Byte` (`UInt8`) | `EPSG:32720` (WGS 84 / UTM 20S), `30.0 m` | Post-event (`2006-07-16`) co-registered surface reflectance raster paired with `change_t1.tif` for Difference / Ratio / Change Vector Analysis (`CVA`) |

---

## 2. Pre-Trained ONNX Semantic Segmentation Model / 四波段语义分割 ONNX 模型

| Model Path / 模型路径 | Opset & Precision | Tensor Signature / 张量规格 | Normalization / 归一化模式 | Semantic Classes / 输出地物类别 (1..4) |
| :--- | :---: | :--- | :---: | :--- |
| `models/landcover_4band_seg.onnx` | ONNX Opset 13 (`Float32`, `< 150 KB`) | Input: `[batch, 4, height, width]` (`B1=Blue, B2=Green, B3=Red, B4=NIR`, dynamic `H, W`)<br>Output: `[batch, 4, height, width]` logits | `Scale01FromMinMax` (`minmax_01`, default) or `Reflectance10000` / `Raw` | `1`: Water / 水体<br>`2`: Vegetation / 植被<br>`3`: Urban & Roads / 建筑与道路<br>`4`: Bare Soil & Dry Land / 裸地与干草地 |

- **Architecture**: Scale-invariant spectral-ratio + local spatial contrast/texture stem followed by multi-scale dilated & residual-skip `Conv2D + ReLU` layers, supporting arbitrary dynamic tile sizes (`64×64`, `128×128`, `256×256`, `512×512`) for seamless 2D Hann-window overlap-tile C++ inference.

---

## 3. Declarative JSON Processing Pipelines / JSON 自动化批处理流水线

| Pipeline File / 流水线模板 | Chained Operations / 算子拓扑 | Outputs / 产出结果 |
| :--- | :--- | :--- |
| `pipelines/ai_landcover_vectorize.json` | `onnx_segmentation` (`tile_size=128`, `overlap=32`, `hann_blending=true`) $\rightarrow$ `vectorize` (`GDALSieveFilter` `min_patch_pixels=8` + `GDALPolygonize`) | Color-mapped 4-class land-cover GeoTIFF (`*_ai_landcover.tif`), pixel-level softmax confidence GeoTIFF (`*_ai_confidence.tif`), and attributed GeoJSON polygons (`*_ai_landcover.geojson` with `class_id`, `class_name`, `area_m2`, `perim_m`) |
| `pipelines/ndvi_otsu_vectorize.json` | `band_math` (`normalized_diff` `(B4 - B3)/(B4 + B3)`) $\rightarrow$ `otsu_threshold` $\rightarrow$ `vectorize` (`min_patch_pixels=6`) | Float32 NDVI index raster (`*_ndvi.tif`), binary Otsu vegetation canopy mask (`*_vegetation_mask.tif`), and GeoJSON vegetation polygons (`*_vegetation_polygons.geojson`) |

### Headless CLI Example / 命令行无头流水线示例

```powershell
.\build\Release\OpenRS-Studio.exe --pipeline samples/pipelines/ai_landcover_vectorize.json --input samples/multispectral_4band.tif --output-dir build/v2_output
```
