# Datasets for the Diagnosis-Aware QLDPC paper

Run this once in Terminal to fetch what can be fetched automatically:

    cd ~/Diagnosis-Aware_QLDPC_Protection_QMIT
    bash download_datasets.sh

| # | Dataset | Folder | How to get it |
|---|---------|--------|---------------|
| 1 | PneumoniaMNIST (MedMNIST+) | datasets/pneumoniamnist | Automatic (script) |
| 2 | BRISC 2025 brain MRI | datasets/brisc2025 | Kaggle account needed |
| 3 | VinDr-CXR chest X-ray | datasets/vindr-cxr | PhysioNet approval needed |
| 4 | BraTS (optional) | not created yet | Registration needed |

## 1. PneumoniaMNIST (automatic)

Source: https://zenodo.org/records/10519652 (official MedMNIST distribution)
License: CC BY 4.0. Cite the MedMNIST v2 paper in the manuscript.

Files (the script verifies each MD5 checksum):

| File | Image size | Size on disk |
|------|-----------|--------------|
| pneumoniamnist.npz | 28 x 28 | 4.2 MB |
| pneumoniamnist_64.npz | 64 x 64 | 20.6 MB |
| pneumoniamnist_128.npz | 128 x 128 | 75.5 MB |
| pneumoniamnist_224.npz | 224 x 224 | 214.4 MB |

Load in Python:

    import numpy as np
    d = np.load("datasets/pneumoniamnist/pneumoniamnist_64.npz")
    print(d.files)   # train_images, train_labels, val_images, val_labels, test_images, test_labels

## 2. BRISC 2025 (Kaggle)

Page: https://www.kaggle.com/datasets/briscdataset/brisc2025

Option A, browser: sign in to Kaggle, open the page, click Download,
then unzip the file into datasets/brisc2025.

Option B, command line:

    pip install kaggle
    # On kaggle.com: Settings > API > Create New Token. Follow Kaggle's
    # instructions for where to save the token on your Mac.
    bash download_datasets.sh

Check the license shown on the Kaggle page before using the data in a paper.

## 3. VinDr-CXR (PhysioNet, restricted access)

Page: https://physionet.org/content/vindr-cxr/
License: PhysioNet Credentialed Health Data License 1.5.0

Steps, all done by you on physionet.org:

1. Create a PhysioNet account.
2. Apply to become a credentialed user.
3. Complete the CITI "Data or Specimens Only Research" training and upload the certificate.
4. Sign the data use agreement on the VinDr-CXR page.
5. Download the files into datasets/vindr-cxr.

Approval is not instant, so start this early. The full dataset is large
(DICOM files). Check the size on the page and your free disk space first.

## 4. BraTS (optional)

Only needed if you want a second MRI benchmark. Access is through
registration on the BraTS challenge site (Synapse). Decide after the pilot.
