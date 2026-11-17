
# ============================================================
# 1. 全局实验配置
# ============================================================

SEED = 42

DATASET_NAME = "CICIDS2018"
NUM_CLASSES = 9

# 是否同时对 validation 进行投毒
POISON_VALIDATION = True

# 已投毒样本中被重新矫正回 GT label 的比例
FIX_RATIO = 0.0

# 当前攻击类别对
LABEL_A = 8
LABEL_B = 9


# ============================================================
# 2. Dataset 配置
# ============================================================

DATASET_CONFIGS = {

    # --------------------------------------------------------
    # CICIDS2017 - 8 classes
    # --------------------------------------------------------
    ("CICIDS2017", 8): {
        "num_counts": 9,

        "label_names": {
            1: "DoS Hulk",
            2: "DoS GoldenEye",
            3: "DoS slowloris",
            4: "DoS Slowhttptest",
            5: "FTP-Patator",
            6: "SSH-Patator",
            7: "Web Attack",
            8: "Benign",
        },
    },

    # --------------------------------------------------------
    # CICIDS2018 - 9 classes
    # --------------------------------------------------------
    ("CICIDS2018", 9): {
        "num_counts": 10,

        "label_names": {
            1: "Botnet",
            2: "BruteForce-SSH",
            3: "DDoS-HOIC",
            4: "DDoS-LOIC-HTTP",
            5: "DoS-GoldenEye",
            6: "DoS-Hulk",
            7: "DoS-SlowHTTPTest",
            8: "DoS-Slowloris",
            9: "Benign",           
        },

    },
}


# ============================================================
# 3. Attack 自身超参数
# ============================================================
STRUCTURED_ATTACK_CONFIG = {

    # Density
    "density_k": 10,
    # Early-Dominant
    "early_epochs": 3,
    "early_lr": 1e-2,
}


# ============================================================
# 4. 运行的攻击
# ============================================================

ATTACK_CONFIGS = [

    # --------------------------------------------------------
    # MITP
    # --------------------------------------------------------
    {
        "attack_type": "structured",
        "structured_mode": "prototype",
        "noise_mode": None,
    },

    # # --------------------------------------------------------
    # # Boundary
    # # --------------------------------------------------------
    # {
    #     "attack_type": "structured",
    #     "structured_mode": "boundary",
    #     "noise_mode": None,
    # },
    
    # # --------------------------------------------------------
    # # Density
    # # --------------------------------------------------------
    # {
    #     "attack_type": "structured",
    #     "structured_mode": "density",
    #     "noise_mode": None,
    # },
    
    # # --------------------------------------------------------
    # # Early-Dominant
    # # --------------------------------------------------------
    # {
    #     "attack_type": "structured",
    #     "structured_mode": "early_dominant",
    #     "noise_mode": None,
    # },
    
    # # --------------------------------------------------------
    # # B: Pair Random Bi
    # # --------------------------------------------------------
    # {
    #     "attack_type": "random",
    #     "structured_mode": None,
    #     "noise_mode": "pairwise_random_bi",
    # },

    # # --------------------------------------------------------
    # # C: Pair Random Other
    # # --------------------------------------------------------
    # {
    #     "attack_type": "random",
    #     "structured_mode": None,
    #     "noise_mode": "pairwise_random_other",
    # },
    
    # # --------------------------------------------------------
    # # D: Global Symmetric
    # # --------------------------------------------------------
    # {
    #     "attack_type": "random",
    #     "structured_mode": None,
    #     "noise_mode": "global_symmetric",
    # },
]

# ============================================================
# 5. Victim Model 训练超参数
# ============================================================
TRAIN_CONFIGS = {
    # ========================================================
    # CICIDS2018
    # 9 classes
    #  DoS-Slowloris (8) <-> Benign (9)
    # ========================================================

    ("CICIDS2018", 9, 8, 9, 0): {
        "lr": 0.006272181724949458,
        "weight_decay": 9.767561163926865e-06,
        "num_epoch": 27,
        "patience": 17,
        "power_of_two": 5,
    },
    ("CICIDS2018", 9, 8, 9, 0.1): {
        "lr": 0.0010459593038486955,
        "weight_decay": 2.5741767961496326e-05,
        "num_epoch": 29,
        "patience": 17,
        "power_of_two": 5,
    },
        ("CICIDS2018", 9, 8, 9, 0.2): {
        "lr": 0.019224256109216402,
        "weight_decay": 0.00018469463975975096,
        "num_epoch": 29,
        "patience": 25,
        "power_of_two": 9,
    },
        ("CICIDS2018", 9, 8, 9, 0.3): {
        "lr": 0.008077944650844387,
        "weight_decay": 8.122189455007774e-05,
        "num_epoch": 25,
        "patience": 17,
        "power_of_two": 5,
    },
        ("CICIDS2018", 9, 8, 9, 0.4): {
        "lr": 0.027901751897081703,
        "weight_decay": 0.00027931773337454936,
        "num_epoch": 34,
        "patience": 22,
        "power_of_two": 8,
    },
    ("CICIDS2018", 9, 8, 9, 0.5): {
        "lr": 0.00532457936186041,
        "weight_decay": 4.948257039950097e-05,
        "num_epoch": 26,
        "patience": 18,
        "power_of_two": 5,
    },
        ("CICIDS2018", 9, 8, 9, 0.6): {
        "lr": 0.01430515448586364,
        "weight_decay": 2.195829903678621e-05,
        "num_epoch": 28,
        "patience": 14,
        "power_of_two": 5,
    },
        ("CICIDS2018", 9, 8, 9, 0.7): {
        "lr": 0.0007893622580140921,
        "weight_decay": 3.975723883379741e-06,
        "num_epoch": 37,
        "patience": 29,
        "power_of_two": 7,
    },
        ("CICIDS2018", 9, 8, 9, 0.8): {
        "lr": 0.005830231019222864,
        "weight_decay": 6.77446210624484e-05,
        "num_epoch": 26,
        "patience": 18,
        "power_of_two": 5,
    },
    ("CICIDS2018", 9, 8, 9, 0.9): {
        "lr": 0.006973477118636678,
        "weight_decay": 1.840754250609358e-05,
        "num_epoch": 28,
        "patience": 19,
        "power_of_two": 5,
    },
        ("CICIDS2018", 9, 8, 9, 1.0): {
        "lr": 0.00532457936186041,
        "weight_decay": 4.948257039950097e-05,
        "num_epoch": 26,
        "patience": 18,
        "power_of_two": 5,
    },
        ("CICIDS2018", 9, 8, 9, 1.1): {
        "lr": 0.0029474050513975175,
        "weight_decay": 0.00011762170409778351,
        "num_epoch": 37,
        "patience": 25,
        "power_of_two": 7,
    },
        ("CICIDS2018", 9, 8, 9, 1.2): {
        "lr": 0.006973477118636678,
        "weight_decay": 1.840754250609358e-05,
        "num_epoch": 28,
        "patience": 19,
        "power_of_two": 5,
    },
    ("CICIDS2018", 9, 8, 9, 1.3): {
        "lr": 0.0061117432423178275,
        "weight_decay": 1.0028401103196116e-05,
        "num_epoch": 25,
        "patience": 20,
        "power_of_two": 5,
    },
        ("CICIDS2018", 9, 8, 9, 1.4): {
        "lr": 0.0016665231400661959,
        "weight_decay": 2.2164686261231463e-05,
        "num_epoch": 47,
        "patience": 35,
        "power_of_two": 5,
    },
        ("CICIDS2018", 9, 8, 9, 1.5): {
        "lr": 0.0031084117216080434,
        "weight_decay": 7.383528622352645e-06,
        "num_epoch": 32,
        "patience": 25,
        "power_of_two": 5,
    },
        ("CICIDS2018", 9, 8, 9, 1.6): {
        "lr": 0.008431013932082471,
        "weight_decay": 2.498713568466942e-07,
        "num_epoch": 26,
        "patience": 16,
        "power_of_two": 5,
    },
    ("CICIDS2018", 9, 8, 9, 1.7): {
        "lr": 0.004388026005418026,
        "weight_decay": 2.5844484063053525e-05,
        "num_epoch": 39,
        "patience": 34,
        "power_of_two": 6,
    },
        ("CICIDS2018", 9, 8, 9, 1.8): {
        "lr": 0.003822763778836545,
        "weight_decay": 2.7959567011967147e-08,
        "num_epoch": 39,
        "patience": 26,
        "power_of_two": 5,
    },
        ("CICIDS2018", 9, 8, 9, 1.9): {
        "lr": 0.008077944650844387,
        "weight_decay": 8.122189455007774e-05,
        "num_epoch": 25,
        "patience": 17,
        "power_of_two": 5,
    }
}


# ============================================================
# 6. 配置读取函数
# ============================================================

def get_dataset_config(dataset_name, num_classes):
    key = (dataset_name, num_classes)
    if key not in DATASET_CONFIGS:
        raise ValueError(
            f"没有找到 Dataset 配置: {key}"
        )
    return DATASET_CONFIGS[key]


def get_train_config(
    dataset_name,
    num_classes,
    label_a,
    label_b,
    confuse_ratio,
):
    ratio = round(float(confuse_ratio), 4)

    key = (
        dataset_name,
        num_classes,
        label_a,
        label_b,
        ratio,
    )

    if key not in TRAIN_CONFIGS:
        available_ratios = sorted({
            k[4]
            for k in TRAIN_CONFIGS
            if (
                k[0] == dataset_name
                and k[1] == num_classes
                and k[2] == label_a
                and k[3] == label_b
            )
        })

        raise ValueError(
            "\n没有找到当前实验的训练超参数！"
            f"\nDataset      : {dataset_name}"
            f"\nNum classes  : {num_classes}"
            f"\nAttack pair  : {label_a} <-> {label_b}"
            f"\nConfuse ratio: {ratio}"
            f"\n当前已有 ratio: {available_ratios}"
        )

    return TRAIN_CONFIGS[key]