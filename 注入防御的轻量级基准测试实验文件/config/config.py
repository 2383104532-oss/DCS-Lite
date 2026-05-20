# 模型API配置汇总
# ⚠️ 上传 GitHub 前请将真实 api_key 替换为占位符
# 示例: "sk-your-api-key" 或 "YOUR_API_KEY_HERE"

MODELS = {
    "deepseek": {
        "api_key": "sk-your-deepseek-api-key",
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-v4-flash"
    },
    "qwen-turbo": {
        "api_key": "sk-your-qwen-api-key",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-turbo"
    },
    "mimo": {
        "api_key": "sk-your-mimo-api-key",
        "base_url": "https://api.xiaomimimo.com/v1",
        "model": "mimo-v2-flash"
    },
    "glm": {
        "api_key": "YOUR_GLM_API_KEY",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-4-flash"
    }
}
