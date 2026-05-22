import time  # 用来计时
import requests
import os
import re
from tavily import TavilyClient
from openai import OpenAI

AGENT_SYSTEM_PROMPT = """
你是一个智能旅行助手。你的任务是分析用户的请求，并使用可用工具一步步地解决问题。

# 可用工具:
- `get_weather(city: str)`: 查询指定城市的实时天气。
- `get_attraction(city: str, weather: str)`: 根据城市和天气搜索推荐的旅游景点。

# 输出格式要求:
你的每次回复必须严格遵循以下格式，包含一对Thought和Action：

Thought: [你的思考过程和下一步计划]
Action: [你要执行的具体行动]

Action的格式必须是以下之一：
1. 调用工具：function_name(arg_name="arg_value")
2. 结束任务：Finish[最终答案]

# 重要提示:
- 每次只输出一对Thought-Action
- Action必须在同一行，不要换行
- 当收集到足够信息可以回答用户问题时，必须使用 Action: Finish[最终答案] 格式结束

请开始吧！
"""

# ------------------------------
# 工具函数：自动计时装饰器
# ------------------------------
def timeit(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"⏱️  {func.__name__} 耗时: {end - start:.2f} 秒")
        return result
    return wrapper

# ------------------------------
# 天气查询（带计时）
# ------------------------------
@timeit
def get_weather(city: str) -> str:
    url = f"https://wttr.in/{city}?format=j1"
    try:
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        current_condition = data['current_condition'][0]
        weather_desc = current_condition['weatherDesc'][0]['value']
        temp_c = current_condition['temp_C']
        return f"{city}当前天气:{weather_desc}，气温{temp_c}摄氏度"
    except:
        return "错误：查询天气失败"

# ------------------------------
# 景点推荐（带计时）
# ------------------------------
@timeit
def get_attraction(city: str, weather: str) -> str:
    api_key = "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"
    if not api_key:
        return "错误：未配置Tavily密钥"
    tavily = TavilyClient(api_key=api_key)
    query = f"'{city}' 在'{weather}'天气下最值得去的旅游景点推荐和美食及推荐理由"
    try:
        response = tavily.search(query=query, search_depth="basic", include_answer=True)
        if response.get("answer"):
            return response["answer"]
        return "未找到推荐景点"
    except:
        return "错误：搜索景点失败"

available_tools = {
    "get_weather": get_weather,
    "get_attraction": get_attraction,
}

# ------------------------------
# LLM 客户端（带计时）
# ------------------------------
class OpenAICompatibleClient:
    def __init__(self, model: str, api_key: str, base_url: str):
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    @timeit
    def generate(self, prompt: str, system_prompt: str) -> str:
        print("正在调用大语言模型...")
        try:
            messages = [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': prompt}
            ]
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=False
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"错误：{str(e)}"

# ------------------------------
# 配置（你只需要填这里）
# ------------------------------
API_KEY = "ms-5747fb1c-2955-4ac2-911a-4601f5d2d940"
BASE_URL = "https://api-inference.modelscope.cn/v1"
MODEL_ID = "deepseek-ai/DeepSeek-V4-Flash"

llm = OpenAICompatibleClient(
    model=MODEL_ID,
    api_key=API_KEY,
    base_url=BASE_URL
)

# ------------------------------
# 主程序（带全局计时 + 每轮计时）
# ------------------------------
total_start = time.time()

user_prompt = "你好，请帮我查询一下今天北京的天气，然后根据天气推荐一个合适的旅游景点和美食。"
prompt_history = [f"用户请求: {user_prompt}"]

print(f"用户输入: {user_prompt}\n" + "="*50)

for i in range(5):
    loop_start = time.time()
    print(f"--- 循环 {i+1} ---\n")

    # LLM 思考
    full_prompt = "\n".join(prompt_history)
    llm_output = llm.generate(full_prompt, system_prompt=AGENT_SYSTEM_PROMPT)

    # 截断多余内容
    match = re.search(r'(Thought:.*?Action:.*?)(?=\n\s*(Thought:|Action:|Observation:)|\Z)', llm_output, re.DOTALL)
    if match:
        llm_output = match.group(1).strip()

    print(f"模型输出:\n{llm_output}\n")
    prompt_history.append(llm_output)

    # 解析 Action
    action_match = re.search(r"Action: (.*)", llm_output, re.DOTALL)
    if not action_match:
        print("❌ 无法解析Action")
        continue

    action_str = action_match.group(1).strip()

    # 结束任务
    if action_str.startswith("Finish"):
        final_answer = re.match(r"Finish\[(.*)\]", action_str).group(1)
        print(f"\n✅ 任务完成！最终答案：{final_answer}")
        break

    # 执行工具
    tool_name = re.search(r"(\w+)\(", action_str).group(1)
    args_str = re.search(r"\((.*)\)", action_str).group(1)
    kwargs = dict(re.findall(r'(\w+)="([^"]*)"', args_str))

    if tool_name in available_tools:
        observation = available_tools[tool_name](**kwargs)
    else:
        observation = "未知工具"

    print(f"Observation: {observation}\n")
    prompt_history.append(f"Observation: {observation}")

    # 本轮循环耗时
    print(f"🔁 循环 {i+1} 总耗时：{time.time() - loop_start:.2f} 秒")
    print("="*50)

# 总耗时
print(f"\n🏁 程序全部执行总耗时：{time.time() - total_start:.2f} 秒")