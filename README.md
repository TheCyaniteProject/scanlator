# Manga Scanlator

Manga Scanlator is an Electron desktop app for translating Japanese manga images to English. [Comic Text Detector](https://github.com/dmMaze/comic-text-detector) locates lettering and [Manga OCR](https://huggingface.co/kha-white/manga-ocr-base) reads Japanese locally. Translation sends recognized dialogue and context from up to three earlier completed pages to OpenAI through the [Codex app server](https://developers.openai.com/codex/app-server). Image files stay on your computer.

## Setup

Install Node.js 22 or newer, Python 3.10–3.12, and a recent [Codex CLI](https://developers.openai.com/codex/cli). Set `SCANLATOR_CODEX` if the executable is outside your PATH.

From the project folder:

```sh
npm ci
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
npm run setup:translation
npm run check:setup
npm start
```

If your Python installation has pip but lacks `ensurepip`, create the environment with `python3 -m venv --without-pip .venv` and use `python3 -m pip --python .venv/bin/python install -r requirements.txt`. Use the same supported Python version for both commands.

On Windows, use `py -3.12 -m venv .venv` and `.venv\Scripts\python.exe -m pip install -r requirements.txt` for the Python steps. You can also use an existing environment by setting `SCANLATOR_PYTHON` to its Python executable. Setup downloads model files to `.models`. Set `SCANLATOR_MODELS` to use another directory.

### OpenAI sign-in

In the app, click **Connect to OpenAI** and finish signing in with ChatGPT in your browser. The app keeps a separate managed Codex sign-in under Electron's user-data directory. The **Translation model** dropdown lists the text models that Codex exposes to your signed-in account. It restores a saved model when available, otherwise preferring `gpt-6-luna` and then the account default or first available model. Use **Refresh models** to fetch the list again.

### NVIDIA GPU setup

CPU mode is the default. To enable GPU mode on a system with a compatible NVIDIA driver, replace the CPU ONNX Runtime package in the same virtual environment. This configuration uses [ONNX Runtime with CUDA 12.8 and cuDNN 9](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).

```sh
.venv/bin/python -m pip uninstall -y onnxruntime
.venv/bin/python -m pip install "onnxruntime-gpu[cuda,cudnn]>=1.23,<1.27"
npm run setup:translation -- --gpu
npm run check:setup -- --gpu
```

Choose **GPU (NVIDIA CUDA)** in the **Run models on** dropdown. The device setting controls local detection and OCR. OpenAI runs translation remotely in both modes. The selection is saved and can be changed between batches or while paused.

## Use

1. Choose **Add images** to select multiple files, or **Add folder** to scan a folder and its subfolders. Pages sort in natural filename order.
2. Choose an output folder, then click **Start**. Click **Start** again after the batch finishes to run every page still in the queue. If you add new pages first, **Start** processes the queued pages. The app saves a translated PNG such as `page-01-en.png` and a UTF-8 text file such as `page-01.txt` containing the recognized Japanese. Name conflicts give both files the same numeric suffix.
3. Click **Pause** at any time. The same button becomes **Resume**, which restarts the interrupted page and keeps completed pages. Click **Start** while paused to restart every page in the queue. The app restores the queue and output folder when reopened.
4. Use **Remove** on a page, **Clear finished** for completed and failed pages, or **Clear All** to stop the batch and empty the queue. Removing entries leaves source images and saved PNGs intact. A save already in progress can finish.

Keep completed pages in the queue to use their dialogue as context. Dialogue from newly processed pages is saved with the queue and survives an app restart. Rerun older pages once to populate their dialogue.

PNG, JPEG, WebP, TIFF, AVIF and GIF are supported. Animated or multi-page inputs use the first frame or page. The app removes lettering using the text detector's mask, then fits English inside the bubble where it can identify the bubble boundary. Text over artwork uses inpainting to fill in the lettering. Stylized sound effects and small furigana can still be missed, and the English needs review.
