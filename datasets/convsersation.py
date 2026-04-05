import dataclasses
from enum import auto, Enum
from typing import List, Tuple

class SeparatorStyle(Enum):
    """
    不同的对话分隔符样式。
    不同的模型（如 Vicuna, Llama2, MPT）对对话轮次的拼接方式有不同要求。
    """
    SINGLE = auto()   # 单一分隔符样式
    TWO = auto()      # 两个不同的分隔符（通常用于 Vicuna，一个分轮次，一个结句）
    MPT = auto()      # MPT 模型的特定样式
    LLAMA2 = auto()   # Llama-2 的 [INST] 样式
    KEYPOINT = auto() # 关键点任务样式
    FACETASK = auto() # 本项目的表情识别/CoT 专用样式

@dataclasses.dataclass
class Conversation:
    """
    对话类：维护对话历史，并根据指定的模版样式生成最终的 Prompt 字符串。
    """
    system: str          # 系统提示词（System Prompt）
    roles: List[str]     # 参与方名称（如 USER, ASSISTANT, TASK）
    messages: List[List[str]] # 存储的具体对话内容
    offset: int          # 对话偏移量
    sep_style: SeparatorStyle = SeparatorStyle.SINGLE
    sep: str = "###"
    sep1: str = "###"
    sep2: str = None
    version: str = "Unknown"

    skip_next: bool = False

    def get_prompt(self):
        """
        核心逻辑：根据 sep_style 将消息列表拼接成一个完整的 Prompt 字符串。
        """
        if self.sep_style == SeparatorStyle.SINGLE:
            if self.system != "":
                ret = self.system + self.sep
            else:
                ret = ""
            for role, message in self.messages:
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    ret += role + ": " + message + self.sep
                else:
                    ret += role + ":"
            return ret
        elif self.sep_style == SeparatorStyle.TWO:
            seps = [self.sep, self.sep2]
            if self.system != "":
                ret = self.system + self.sep[0]
            else:
                ret = ""
            for i, (role, message) in enumerate(self.messages):
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    ret += role + ": " + message + seps[i % 2]
                else:
                    ret += role + ":"
            return ret
        
        # 本地表情分析任务样式：支持三元组 (TASK, USER, ASSISTANT)
        elif self.sep_style == SeparatorStyle.KEYPOINT or self.sep_style == SeparatorStyle.FACETASK:
            seps = [self.sep, self.sep1, self.sep2]
            if self.system != "":
                ret = self.system + self.sep[0]
            else:
                ret = ""
            for i, (role, message) in enumerate(self.messages):
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    # 循环使用三种不同的分隔符
                    ret += role + ": " + message + seps[i % 3]
                else:
                    ret += role + ":"
            return ret
            
        elif self.sep_style == SeparatorStyle.LLAMA2:
            seps = [self.sep, self.sep2]
            if self.system != "":
                ret = self.system
            else:
                ret = "[INST] "
            for i, (role, message) in enumerate(self.messages):
                if message:
                    if i == 0:
                        ret += message + " "
                    else:
                        ret += role + " " + message + seps[i % 2]
                else:
                    ret += role
            return ret

        if self.sep_style == SeparatorStyle.MPT:
            if self.system != "":
                ret = self.system + self.sep
            else:
                ret = ""
            for role, message in self.messages:
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    ret += role + message + self.sep
                else:
                    ret += role
            return ret
        else:
            raise ValueError(f"Invalid style: {self.sep_style}")

    def append_message(self, role, message):
        """添加一条对话消息"""
        self.messages.append([role, message])

    def get_images(self, return_pil=False):
        """从对话历史中提取并处理图片"""
        images = []
        for i, (role, msg) in enumerate(self.messages[self.offset:]):
            if i % 2 == 0:
                if type(msg) is tuple:
                    import base64
                    from io import BytesIO
                    from PIL import Image
                    msg, image, image_process_mode = msg
                    # 处理图片的形状（裁剪/补齐/缩放）
                    if image_process_mode == "Pad":
                        # 将图片补齐为正方形，背景颜色为特定灰色
                        def expand2square(pil_img, background_color=(122, 116, 104)):
                            width, height = pil_img.size
                            if width == height:
                                return pil_img
                            elif width > height:
                                result = Image.new(pil_img.mode, (width, width), background_color)
                                result.paste(pil_img, (0, (width - height) // 2))
                                return result
                            else:
                                result = Image.new(pil_img.mode, (height, height), background_color)
                                result.paste(pil_img, ((height - width) // 2, 0))
                                return result
                        image = expand2square(image)
                    elif image_process_mode == "Resize":
                        image = image.resize((224, 224))
                    
                    # 动态调整图片尺寸，保留长宽比
                    max_hw, min_hw = max(image.size), min(image.size)
                    aspect_ratio = max_hw / min_hw
                    max_len, min_len = 800, 400
                    shortest_edge = int(min(max_len / aspect_ratio, min_len, min_hw))
                    longest_edge = int(shortest_edge * aspect_ratio)
                    W, H = image.size
                    if H > W:
                        H, W = longest_edge, shortest_edge
                    else:
                        H, W = shortest_edge, longest_edge
                    image = image.resize((W, H))
                    
                    if return_pil:
                        images.append(image)
                    else:
                        buffered = BytesIO()
                        image.save(buffered, format="JPEG")
                        img_b64_str = base64.b64encode(buffered.getvalue()).decode()
                        images.append(img_b64_str)
        return images

    def to_gradio_chatbot(self):
        """将对话历史转换为 Gradio Chatbot 可用的格式"""
        ret = []
        for i, (role, msg) in enumerate(self.messages[self.offset:]):
            if i % 2 == 0:
                if type(msg) is tuple:
                    import base64
                    from io import BytesIO
                    msg, image, image_process_mode = msg
                    image = image.resize((image.size[0] // 2, image.size[1] // 2)) # 缩小一半用于显示
                    buffered = BytesIO()
                    image.save(buffered, format="JPEG")
                    img_b64_str = base64.b64encode(buffered.getvalue()).decode()
                    img_str = f'<img src="data:image/png;base64,{img_b64_str}" alt="user upload image" />'
                    msg = msg.replace('<image>', img_str)
                ret.append([msg, None])
            else:
                ret[-1][-1] = msg
        return ret

    def copy(self):
        return Conversation(
            system=self.system,
            roles=self.roles,
            messages=[[x, y] for x, y in self.messages],
            offset=self.offset,
            sep_style=self.sep_style,
            sep=self.sep,
            sep1=self.sep1,
            sep2=self.sep2)

# --- 预定义模版库 ---

# 1. 经典的 Vicuna 模版
conv_vicuna_v1 = Conversation(
    system="",
    roles=("USER", "ASSISTANT"),
    version="v1",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.TWO,
    sep=" ",
    sep2="</s>",
)

# 2. 简单的 Question-Answer 模版
conv_simple = Conversation(
    system="",
    roles=("Question", "Answer"),
    version="v1",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.TWO,
    sep="\n",
    sep2="</s>",
)

# 3. 核心：本项目的表情识别任务模版
conv_face_task = Conversation(
    system="You are a helpful face analysis assistant. ", 
    # 自定义三个角色：TASK (任务指令), USER (用户提议), ASSISTANT (模型回答)
    roles=("TASK", "USER", "ASSISTANT"),
    version="face_task",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.FACETASK,
    sep="\n",
    sep1="\n",
    sep2="</s>",
)

# 4. Llama-2 的模版
conv_llama2 = Conversation(
    system="",
    roles=("[INST]", "[/INST]"),
    version="v1",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.LLAMA2,
    sep=" ",
    sep2=" </s><s>",
)

default_conversation = conv_simple

if __name__ == "__main__":
    # 测试打印默认 Prompt
    print(default_conversation.get_prompt())