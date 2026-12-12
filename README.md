# 🎨 STYLEFORGE AI
### Arbitrary Neural Style Transfer Using Adaptive Instance Normalization (AdaIN)

**Transform ordinary photographs into artistic creations using deep learning.**

🚀 **[Live Demo — Try StyleForge AI](https://adain-neural-style-transfer-7dxl.onrender.com/)**

💻 **[GitHub Repository — Source Code](https://github.com/ritikasainii1234-cloud/AdaIN-Neural-Style-Transfer)**

---

## 📌 Project Overview

**StyleForge AI** is a web application that performs **arbitrary neural style transfer** using **Adaptive Instance Normalization (AdaIN)**. It combines the structure of a content image with the artistic style of any reference image.

Unlike the original optimization-based style transfer, which iterates for every output image, AdaIN stylizes an image in a **single forward pass** and works with **any style image**, without training a separate model per style.

The project combines **PyTorch** (model), **Flask** (web app) and **Render** (cloud deployment).

---

## ✨ Key Features

- 🎨 **Arbitrary style transfer:** use any style image, no retraining needed.
- 🧠 **VGG feature extraction:** frozen pretrained VGG encoder (up to `relu4_1`).
- ⚡ **AdaIN:** transfers style by matching channel-wise mean and standard deviation.
- 🎚️ **Style-strength slider (alpha, 0 to 1):** blends stylized and original content features.
- 🖼️ **Custom uploads:** JPG, JPEG or PNG, up to 20 MB each.
- 🔄 **Trained decoder:** reconstructs the stylized image from the transformed features.
- 📥 **Download result:** save the generated image from the browser.
- 🖼️ **Example gallery and FAQ** built into the page.
- 💻 **CPU inference:** no GPU needed to run the app.
- ☁️ **Cloud deployment:** publicly available on Render.

---

## 🧠 System Architecture

StyleForge AI uses an **Encoder → AdaIN → Decoder** architecture.

```text
       CONTENT IMAGE                  STYLE IMAGE
             |                             |
             v                             v
       +-------------+               +-------------+
       | VGG Encoder |               | VGG Encoder |   (same frozen weights)
       +-------------+               +-------------+
             |                             |
             v                             v
      Content Features c            Style Features s
             |                             |
             +-------------+---------------+
                           |
                           v
                    +-------------+
                    |    AdaIN    |   t = AdaIN(c, s)
                    +-------------+
                           |
                           v
                 +--------------------+
                 |    Alpha blend     |   α·t + (1 − α)·c
                 +--------------------+
                           |
                           v
                    +-------------+
                    |   Decoder   |
                    +-------------+
                           |
                           v
                    STYLIZED IMAGE
```

### Components

**1. VGG Encoder** — A pretrained VGG-19 (`vgg_normalised.pth`), truncated at `relu4_1` and frozen. It extracts features from both images. Input images are resized to 512×512.

**2. AdaIN** — Aligns the channel-wise mean and standard deviation of the content features with those of the style features. It has no learnable parameters.

**3. Alpha blend** — Interpolates between the stylized features and the original content features, controlling style strength.

**4. Decoder** — A convolutional decoder (`decoder_final.pth`) that mirrors the encoder, using nearest-neighbor upsampling and reflection padding, and maps features back to an RGB image.

**5. Flask web app** — Handles uploads, validation, inference and display of results.

---

## 🔬 How AdaIN Works

```text
AdaIN(c, s) = σ(s) × [(c − μ(c)) / σ(c)] + μ(s)
```

- **c:** content feature map
- **s:** style feature map
- **μ, σ:** channel-wise mean and standard deviation

### Inference steps

1. The user uploads a content image and a style image and sets alpha.
2. Both images are resized to 512×512 and converted to tensors.
3. The frozen VGG encoder extracts `relu4_1` features from each image.
4. AdaIN aligns the content statistics to the style statistics.
5. The result is blended with the content features using alpha.
6. The decoder generates the stylized image, which is saved as a PNG and shown in the browser.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Image Processing | Pillow |
| Feature Extractor | Pretrained VGG-19 (`vgg_normalised.pth`) |
| Algorithm | AdaIN |
| Backend | Flask, Flask-WTF / WTForms, Werkzeug |
| Frontend | HTML, CSS, JavaScript, Bootstrap 5, Font Awesome, Google Fonts |
| Serving | Gunicorn |
| Deployment | Render |
| Version Control | Git, Git LFS, GitHub |

---

## 📁 Project Structure

```text
AdaIN-Neural-Style-Transfer/
│
├── Demo_IO_Images/            # example inputs (i-p) and outputs (o-p) used by the web page
│
├── NST_Code/
│   ├── app.py                 # Flask app + inference
│   ├── train.py               # decoder training script
│   ├── utils/
│   │   ├── models.py          # VGGEncoder and Decoder
│   │   └── utils.py           # AdaIN, mean/std, dataset and transforms
│   ├── templates/
│   │   └── index.html         # web interface
│   ├── experiment/
│   │   └── final_exp/         # decoder_final.pth, options.txt, training samples
│   ├── content_data/          # small sample content images
│   ├── style_data/            # small sample style images
│   ├── vgg_normalised.pth     # pretrained VGG weights (Git LFS)
│   └── adain_algo.png
│
├── code.ipynb                 # VGG feature-map visualization notebook
├── requirements.txt
├── Procfile.txt
├── .gitattributes
├── .gitignore
└── README.md
```

`NST_Code/static/uploads/` is created automatically at runtime and is not tracked by Git.

**Model checkpoints (stored with Git LFS):**

- `NST_Code/vgg_normalised.pth` — pretrained VGG encoder weights
- `NST_Code/experiment/final_exp/decoder_final.pth` — trained decoder weights

---

## ⚙️ Installation and Setup

> **Git LFS is required.** The `.pth` files are stored with Git LFS. Without it you will only get tiny pointer files and the app will fail to load the models.

### Step 1: Install Git LFS and clone

```bash
git lfs install
git clone https://github.com/ritikasainii1234-cloud/AdaIN-Neural-Style-Transfer.git
cd AdaIN-Neural-Style-Transfer
git lfs pull
```

### Step 2: Create and activate a virtual environment

Python 3.10 or 3.11 is recommended (the pinned `torch==2.2.2` does not support newer versions).

```bash
python -m venv .venv
```

**Windows:** `.venv\Scripts\Activate.ps1`  
**Linux/macOS:** `source .venv/bin/activate`

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the application

```bash
cd NST_Code
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## 🏋️ Model Training

Only the **decoder** is trained. The VGG encoder stays frozen and AdaIN has no parameters.

### Training pipeline (`NST_Code/train.py`)

1. Load content and style images from two folders (resize to 512, random crop to 256).
2. Encode both batches with the frozen VGG encoder.
3. Apply AdaIN on the `relu4_1` features to get the target features `t`.
4. Decode `t` into a generated image `g`.
5. Re-encode `g` with the same frozen VGG encoder.
6. Compute the content and style losses.
7. Update the decoder with Adam (only decoder weights change).

### Training objective

```text
Total Loss = Content Loss + λ × Style Loss
```

- **Content loss:** MSE between the encoded generated image (`relu4_1`) and the AdaIN target `t`.
- **Style loss:** MSE between the channel-wise mean and standard deviation of the generated and style features, summed over four VGG layers (`relu1_1` to `relu4_1`).
- **λ:** style weight.

### Settings of the final run (`experiment/final_exp/options.txt`)

| Parameter | Value |
|---|---|
| Content images | COCO 2017 image folder |
| Style images | Separate style image folder |
| Epochs | 200 |
| Batch size | 16 |
| Optimizer | Adam, learning rate 1e-4, decay 5e-5 |
| Content weight | 1.0 |
| Style weight (λ) | 10 |
| Image size | resize 512, random crop 256 |
| Checkpoint / sample interval | every 20 epochs |

Intermediate outputs of this run are saved as `sample_iter_20.png` to `sample_iter_200.png` in the same folder.

### Reproducing the run

The defaults in `train.py` are for a short test run (1 epoch, batch size 4, style weight 5), so pass the final settings explicitly:

```bash
cd NST_Code
python train.py \
  --content_dir /path/to/coco_images \
  --style_dir /path/to/style_images \
  --vgg vgg_normalised.pth \
  --experiment final_exp \
  --batch_size 16 --epochs 200 \
  --lr 1e-4 --lr_decay 5e-5 \
  --content_weight 1.0 --style_weight 10 \
  --save_interval 20
```

A CUDA GPU is used automatically if available. Checkpoints are written as `experiment/<name>/decoder_<epoch>.pth`.

---

## 🖼️ Results

| Content | Style | Result |
|---|---|---|
| ![content](Demo_IO_Images/i-p/i_p_image.jpg) | ![style 1](Demo_IO_Images/i-p/style%201.png) | ![output 1](Demo_IO_Images/o-p/o_p_style%201.jpg) |
| ![content](Demo_IO_Images/i-p/i_p_image.jpg) | ![style 2](Demo_IO_Images/i-p/style%202.jpg) | ![output 2](Demo_IO_Images/o-p/o_p_style%202.jpg) |

---

## ☁️ Deployment

StyleForge AI is deployed on **Render** as a Flask web service served with Gunicorn.

### 🌐 Live Application

### [🎨 Launch StyleForge AI](https://adain-neural-style-transfer-7dxl.onrender.com/)

> **Note:** The app runs on Render's free tier with CPU-only inference. The first load after inactivity, and each stylization, can take extra time.

---

## ⚠️ Current Limitations

- Both images are resized to a fixed **512×512**, so the aspect ratio is not preserved.
- Inference runs on **CPU** only, so it is slow on the free hosting tier.
- Style quality depends on the decoder training data and the style image.

---

## 🚀 Future Enhancements

- Preserve aspect ratio and support higher-resolution output.
- GPU inference for faster stylization.
- Train on larger and more varied style datasets.
- Color preservation option.
- Blend multiple styles.
- Improve mobile responsiveness.

---

## 📚 Research Reference

**Huang, X., & Belongie, S. (2017).**
*Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization.*
Proceedings of the IEEE International Conference on Computer Vision (ICCV).

---

## 👩‍💻 Project Information

**Project Name:** STYLEFORGE AI

**Project Title:** Arbitrary Neural Style Transfer Using Adaptive Instance Normalization (AdaIN)

**Domain:** Artificial Intelligence | Deep Learning | Computer Vision

**Project Type:** Personal AI/ML Portfolio Project

**Technologies:** Python, PyTorch, VGG, AdaIN, Flask, Render

**Live Demo:** [StyleForge AI Web Application](https://adain-neural-style-transfer-7dxl.onrender.com/)

**Source Code:** [GitHub Repository](https://github.com/ritikasainii1234-cloud/AdaIN-Neural-Style-Transfer)

---

### 🎨 STYLEFORGE AI — Where Deep Learning Meets Creativity
