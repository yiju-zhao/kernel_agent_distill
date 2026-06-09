#!/bin/bash
# ====================== CANN + ATB 环境配置脚本 ======================
# 用途：定义CANN和ATB的set_env.sh路径，加载后供Python程序读取
# 使用方法：source cann_atb_env.sh
# ====================================================================
# 【用户必填】修改为你的CANN set_env.sh 绝对路径
export CANN_SET_ENV_PATH="/home/s00574452/cann/850b063/ascend-toolkit/set_env.sh"
# 【用户必填】修改为你的ATB set_env.sh 绝对路径
export ATB_SET_ENV_PATH="/home/s00574452/cann/850b063/nnal/atb/set_env.sh"