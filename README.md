# Cat Audio Segmenter

用来从音频或视频文件的音轨中自动检测并切分音频段落，支持静音过滤与自动导出片段。可批量处理目录，视频会先抽取音轨再分析。
可以在视频或者音频提取需要的特征音频（像各种宠物叫声）并且最后根据模型训练出来的音频类别分类输出。

- 支持本地单文件、目录批处理、URL 列表下载（media_urls.txt）后再处理。支持音频和视频格式；视频会先抽取音轨再进入后续流程。
- 下载去重，--dedup-downloads：对 _downloads 按文件内容 SHA-256 去重，删除重复文件并输出报告。
- 下载素材预筛选（批量初筛）--prefilter-downloads：对 _downloads 中素材做滑窗分类。统计命中窗口数/平均概率/主导标签占比，达到条件才保留并移动到 _downloads1。可导出命中窗口短音频供人工复核，可输出 review manifest JSON。
- 检测非静音片段并切分导出，用 RMS（音量）阈值检测“有声音区间”。可设置最短时长、最大静音容忍、前后 padding、最大片段时长。可按固定时长强制切片（--fixed-duration）。
- 可加载训练好的模型（--model-path）对片段分类。低于阈值（--model-threshold）的结果会被过滤。分类导出时按训练模型的训练集类别分类到文件夹保存（如 outputs/某类别/*.wav）。结果按类别分文件夹保存（比如 meow/、non_meow/ 等）。
- 模型训练能力（独立脚本）cat_meow_classifier.py 可训练音频分类 CNN 模型并保存权重，供主流程推理使用。


## 用法

## 处理文件：

下载去重
```bash
python cat_audio_segmenter.py --input-dir media_input --dedup-downloads
```
对media_input/_downloads文件夹下所有文件去重处理

下载素材初步筛选（模型判断，命中才移到 _downloads1）
```bash
python cat_audio_segmenter.py --input-dir media_input --prefilter-downloads --model-path models\meow_cnn.pt
```



一步到位（只下载+只提取）
```bash
python cat_audio_segmenter.py --input-dir "media_input" --output-dir "outputs" --model-path models/meow_cnn.pt
```

只下载  URL 列表下载（media_urls.txt文件下所有链接）到_downloads
```bash
python cat_audio_segmenter.py --input-dir "media_input" --download-only
```
只提取（不下载，处理 _downloads 里的素材）
```bash
python cat_audio_segmenter.py --input-dir "media_input" --process-only --output-dir "outputs" --model-path models/meow_cnn.pt
```

只分类整段（不切分，读取并分类 `media_input/_downloads` 下已下载的完整素材）
```bash
python cat_audio_segmenter.py --input-dir "media_input" --classify-only --output-dir "outputs" --model-path models/meow_cnn.pt
```
固定时长切片（例如每段 8 秒）
```bash
python cat_audio_segmenter.py --input-dir media_input --output-dir outputs --fixed-duration 8
```

## 深度学习模型

训练模型：

```bash
python cat_meow_classifier.py "cat_meow_dataset" --output models/meow_cnn.pt --device cpu --weight-decay 1e-4 --early-stop 5
```

## 文件存放
将视频或者音频文件放到media_input文件夹里，会自动提取猫咪叫声音频到outputs中。