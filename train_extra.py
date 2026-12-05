"""
train_extra.py
==============
Runs train.py unchanged, but with the extra backbones from model_extra.py.

    python train_extra.py --model_mode convnext_tiny --seed 42 --run_name convnext_tiny_seed42
"""

import train
import model_extra

train.build_model = model_extra.build_model_extra
train.VALID_MODES = model_extra.EXTRA_MODES

if __name__ == "__main__":
    train.main()