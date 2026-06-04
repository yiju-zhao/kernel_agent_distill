import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from load import categorize, load


def test_categorize_precedence():
    assert categorize("80_Gemm_Max_Subtract_GELU") == "Gemm"
    assert categorize("18_Matmul_Sum_Max_AvgPool_LogSumExp_LogSumExp") == "Matmul"
    assert categorize("1_Conv2D_ReLU_BiasAdd") == "Conv2d"            # case-insensitive
    assert categorize("13_ConvTranspose3d_Mean_Add_Softmax_Tanh_Scaling") == "ConvTranspose3d"
    assert categorize("28_BMM_InstanceNorm_Sum_ResidualAdd_Multiply") == "BMM"


def test_load_shape_and_columns():
    dp, dr = load()
    assert len(dp) == 100
    for col in ["name", "category", "correct", "final_speedup", "decoy",
                "round0_correct", "feedback_fixed", "n_triton_jit", "uses_tl_dot"]:
        assert col in dp.columns
    assert int(dp["correct"].sum()) == 100
    assert int(dp["category"].value_counts().sum()) == 100
    assert len(dr) >= 100  # at least one round row per problem


def test_feedback_fixed_logic():
    dp, _ = load()
    sub = dp[(dp.correct) & (dp.best_round > 0)]
    assert bool(sub["feedback_fixed"].all())
