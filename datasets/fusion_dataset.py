"""
==============================================================
PrismShieldAI

Fusion Dataset

Loads synchronized

• Face Image
• Audio
• Label

for multimodal training.

==============================================================
"""

from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch

from PIL import Image

from torch.utils.data import Dataset

from torchvision import transforms

from transformers import AutoProcessor

# ==============================================================
# PROJECT ROOT
# ==============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ==============================================================
# FUSION DATASET
# ==============================================================

class FusionDataset(Dataset):

    def __init__(

        self,

        dataframe,

        processor,

        image_size=224,

        max_audio_length=80000,

    ):

        super().__init__()

        self.dataframe = dataframe.reset_index(drop=True)

        self.processor = processor

        self.max_audio_length = max_audio_length

        self.image_transform = transforms.Compose([

            transforms.Resize(

                (image_size, image_size)

            ),

            transforms.ToTensor(),

            transforms.Normalize(

                mean=[0.485, 0.456, 0.406],

                std=[0.229, 0.224, 0.225],

            ),

        ])

    # ==========================================================
    # LENGTH
    # ==========================================================

    def __len__(self):

        return len(self.dataframe)

    # ==========================================================
    # GET ITEM
    # ==========================================================

    def __getitem__(

        self,

        index,

    ):

        row = self.dataframe.iloc[index]

        # ------------------------------------------------------
        # LABEL
        # ------------------------------------------------------

        label = 1 if row["label"] == "real" else 0

        # ------------------------------------------------------
        # IMAGE PATH
        # ------------------------------------------------------

        image_path = (

            PROJECT_ROOT

            / "processed_faces"

            / row["label"]

            / Path(row["image_path"]).name

        )

        image = Image.open(

            image_path

        ).convert("RGB")

        image = self.image_transform(

            image

        )

        # ------------------------------------------------------
        # AUDIO PATH
        # ------------------------------------------------------

        audio_path = (

            PROJECT_ROOT

            / "processed_audio"

            / row["label"]

            / Path(row["audio_path"]).name

        )

        # ------------------------------------------------------
        # LOAD AUDIO
        # ------------------------------------------------------

        waveform, sample_rate = librosa.load(

            audio_path,

            sr=16000,

            mono=True,

        )
        
        
        
        # ------------------------------------------------------
        # CROP
        # ------------------------------------------------------

        waveform = waveform[: self.max_audio_length]

        # Keep the original audio length here.
        # AutoProcessor will handle zero-padding.

        waveform = waveform.astype(np.float32)

        # ------------------------------------------------------
        # WAV2VEC2 PROCESSOR
        # ------------------------------------------------------

        audio = self.processor(

            waveform,

            sampling_rate=16000,

            return_tensors="pt",

            padding="max_length",

            truncation=True,

            max_length=self.max_audio_length,

            return_attention_mask=True,

        )

        # ------------------------------------------------------
        # ATTENTION MASK
        # ------------------------------------------------------

        if hasattr(audio, "attention_mask"):

            attention_mask = audio.attention_mask.squeeze(0)

        else:

            attention_mask = torch.ones_like(

                audio.input_values.squeeze(0)

            )

        # ------------------------------------------------------
        # RETURN SAMPLE
        # ------------------------------------------------------

        return {

            "image": image,

            "input_values": audio.input_values.squeeze(0),

            "attention_mask": attention_mask,

            "label": torch.tensor(

                label,

                dtype=torch.long,

            ),

            "sample_id": int(

                row["sample_id"]

            ),

            "video_id": int(

                row["video_id"]

            ),

            "image_path": str(

                image_path

            ),

            "audio_path": str(

                audio_path

            ),

        }


# ==============================================================
# DATASET TEST
# ==============================================================

if __name__ == "__main__":

    print()

    print("=" * 60)

    print("FUSION DATASET TEST")

    print("=" * 60)

    processor = AutoProcessor.from_pretrained(

        "facebook/wav2vec2-base"

    )

    dataframe = pd.read_csv(

        PROJECT_ROOT

        / "processed_dataset"

        / "research_dataset.csv"

    )

    train_dataframe = dataframe[

        dataframe["split"] == "train"

    ].reset_index(

        drop=True

    )

    print()

    print("Train Samples :", len(train_dataframe))

    dataset = FusionDataset(

        dataframe=train_dataframe,

        processor=processor,

    )

    sample = dataset[0]

    print()

    print("=" * 60)

    print("SAMPLE")

    print("=" * 60)

    print("Image Shape        :", sample["image"].shape)

    print("Audio Shape        :", sample["input_values"].shape)

    print("Attention Mask     :", sample["attention_mask"].shape)

    print("Label              :", sample["label"])

    print("Sample ID          :", sample["sample_id"])

    print("Video ID           :", sample["video_id"])

    print()

    print("Image Path:")

    print(sample["image_path"])

    print()

    print("Audio Path:")

    print(sample["audio_path"])

    print()

    print("=" * 60)

    print("FusionDataset Ready!")

    print("=" * 60)