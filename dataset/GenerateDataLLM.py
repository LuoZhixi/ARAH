import os
import re
import torch
import scipy.io as scio
from PIL import Image
import json
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler
from transformers import AutoModelForVision2Seq, AutoProcessor

# 设置中文字体支持（可选）
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]


class BatchModalCompletion:
    def __init__(self, qwen_model_path, sdxl_model_path, dataset, device=0):
        """
        初始化批量模态补全工具

        Args:
            qwen_model_path: Qwen2.5-VL-7B-Instruct模型路径
            sdxl_model_path: Stable Diffusion XL模型路径
        """
        self.device = device
        print(f"使用设备: {self.device}")

        self.dataset = dataset

        # 定义所有路径
        self.original_data_paths = {
            "image_index": "/home/lzx/dataSet/original/clip-hash-dataset/nuswide/mat/index.mat",
            "text_captions": "/home/lzx/dataSet/original/clip-hash-dataset/nuswide/mat/caption.txt",
            # "tags_dir": "/home/lzx/dataSet/original/clip-hash-dataset/nuswide/images/mirflickr/meta/tags/"
        }

        self.generated_data_paths = {
            "image_dir": "/home/lzx/dataSet/original/GenerateLLM-dataset/nuswide/images/",
            "image_index": "/home/lzx/dataSet/original/GenerateLLM-dataset/nuswide/mat/index.mat",
            "text_captions": "/home/lzx/dataSet/original/GenerateLLM-dataset/nuswide/mat/caption.mat",
            "captions_jsonl": "/home/lzx/dataSet/original/GenerateLLM-dataset/nuswide/mat/caption.jsonl"
        }

        # 创建输出目录
        os.makedirs(self.generated_data_paths["image_dir"], exist_ok=True)
        os.makedirs(os.path.dirname(self.generated_data_paths["image_index"]), exist_ok=True)
        os.makedirs(os.path.join(self.generated_data_paths["image_dir"], 'prompt_info'), exist_ok=True)
        os.makedirs(os.path.dirname(self.generated_data_paths["captions_jsonl"]), exist_ok=True)

        # 加载原始数据
        self.original_images, self.original_texts = self._load_mat_file(self.original_data_paths)

        # 加载模型
        self.qwen_model, self.qwen_processor = self._load_qwen_model(qwen_model_path)
        self.sdxl_pipeline = self._load_sdxl_model(sdxl_model_path)

        # 记录生成的文件路径
        self.generated_image_paths = []
        self.generated_texts = []

        # 2. 加一条“文本→提示词”专用缓存，避免重复生成
        self._prompt_cache = {}

    def _load_mat_file(self, file_paths):
        """加载mat格式文件"""
        try:
            if self.dataset == 'mirflickr':
                captions = scio.loadmat(file_paths["text_captions"])["caption"].squeeze(0).squeeze(-1)
                indexs = scio.loadmat(file_paths["image_index"])["index"]
            elif self.dataset == 'nuswide':
                with open(file_paths["text_captions"], 'r', encoding='utf-8') as file:
                    lines = [line.strip() for line in file]
                # 将列表转换为 NumPy 数组
                captions = np.array(lines, dtype=str)
                indexs = scio.loadmat(file_paths["image_index"])["index"]
            elif self.dataset == 'coco':
                captions = scio.loadmat(file_paths["text_captions"])["caption"].squeeze(0)
                indexs = scio.loadmat(file_paths["image_index"])["index"]

            return indexs, captions
        except Exception as e:
            print(f"加载MAT文件出错 {file_paths}: {str(e)}")
            raise

    def _load_qwen_model(self, model_path):
        print(f"Loading Qwen2.5-VL model: {model_path}")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
        model = AutoModelForVision2Seq.from_pretrained(
            model_path,
            quantization_config=quantization_config,
            # device_map="auto",
            trust_remote_code=True
        )
        model = model.to(self.device)
        model.eval()
        return model, processor

    def _load_sdxl_model(self, model_path):
        """加载Stable Diffusion XL模型"""
        print(f"正在加载Stable Diffusion XL模型: {model_path}")

        pipeline = StableDiffusionXLPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            use_safetensors=True,
            variant="fp16"
        )
        pipeline = pipeline.to(self.device)

        # 使用Euler Ancestral调度器，生成质量更好
        pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(pipeline.scheduler.config)

        # 启用xFormers加速（如果安装了）
        try:
            pipeline.enable_xformers_memory_efficient_attention()
            print("使用xFormers加速功能")
        except ImportError:
            print("未安装xFormers，将不使用其加速功能")

        print("Stable Diffusion XL模型加载完成")
        return pipeline

    def construction_tags(self, image_path):
        # 1. 取出数字
        idx = re.search(r'(\d+)', os.path.basename(image_path)).group(1)  # → '1'

        # 2. 构造标签文件路径并读取
        tags_file = f'{self.original_data_paths["tags_dir"]}tags{idx}.txt'  # → 'tags1.txt'
        if not os.path.exists(tags_file):
            raise FileNotFoundError(tags_file)

        with open(tags_file, 'r', encoding='utf-8') as f:
            tag_list = [line.strip() for line in f if line.strip()]  # 每行一个标签

        # 3. 拼成英文标签字符串
        tags_str = ', '.join(tag_list)

        return tags_str

    def process_image_to_text(self, start_idx=0, end_idx=None, batch_size=10):
        """
        批量处理图像到文本的转换（补全文本模态）

        Args:
            start_idx: 开始索引
            end_idx: 结束索引，None表示处理到最后
            batch_size: 批处理大小
        """
        num_samples = len(self.original_images)
        end_idx = end_idx or num_samples

        print(f"开始处理图像转文本，范围: {start_idx} - {end_idx}，共 {end_idx - start_idx} 个样本")

        # 创建进度条
        pbar = tqdm(range(start_idx, end_idx, batch_size), desc="图像转文本处理")

        for i in pbar:
            batch_end = min(i + batch_size, end_idx)

            for j in range(i, batch_end):
                try:
                    # 获取图像路径（假设original_images中存储的是相对路径或绝对路径）
                    image_path = self.original_images[j].strip()

                    if not os.path.exists(image_path):
                        print(f"图像文件不存在: {image_path}，跳过该样本")
                        continue

                    # 读取图像
                    image = Image.open(image_path).convert("RGB")

                    # 获取标签  coco nuswide 没有tags
                    # tags_str = self.construction_tags(image_path)
                    # user_msg = f"Tags: {tags_str}"

                    # 生成提示词
                    system_msg = (
                        "You are a helpful image caption expert."
                        # "With the help of given image tags,"
                        "Please output a single English sentence that accurately and vividly describes the given image,"
                        "The description should be accurate and comprehensive detailed, including specific attributes, such as objects, colors, scenes, actions, and other information."
                        "only describe what you see."
                        "Try to use proper nouns to address objects and avoid using generic words instead"
                    )

                    # 生成文本
                    # 1. 构造 OpenAI-style 图文对话字符串
                    conversation = [
                        {"role": "system", "content": [{"type": "text", "text": system_msg}]},
                        {"role": "user", "content": [
                            {"type": "image", "image": image},
                            # {"type": "text", "text": user_msg}
                        ]}
                    ]
                    prompt = self.qwen_processor.apply_chat_template(conversation, add_generation_prompt=True)

                    # 2. 用 Processor 同时编码图文
                    inputs = self.qwen_processor(text=prompt, images=image, return_tensors="pt").to(self.device)

                    # 3. 推理
                    with torch.no_grad():
                        out = self.qwen_model.generate(
                            **inputs,
                            max_new_tokens=128,  # 足够描述，别贪多
                            temperature=0.5,  # 降低随机性
                            top_p=0.85,
                            repetition_penalty=1.05,  # 避免重复形容词
                            do_sample=True
                        )

                    # 4. 解码
                    response = self.qwen_processor.decode(
                        out[0][len(inputs.input_ids[0]):],
                        skip_special_tokens=True
                    ).strip()
                    response = response.replace('"', '')  # 去掉可能自带引号

                    # 保存生成的文本
                    self.generated_texts.append(response)

                    # 更新进度条
                    pbar.set_postfix({"已处理": j - start_idx + 1, "剩余": end_idx - j - 1})

                    # ############### 保存生成记录 #########################
                    line = {
                        "index": j,
                        "image_path": image_path,
                        "caption": response  # 英文描述
                    }

                    captions_dir = self.generated_data_paths["captions_jsonl"]
                    with open(captions_dir, "a", encoding="utf-8") as f:
                        f.write(json.dumps(line, ensure_ascii=False) + "\n")
                    # #################################################

                except Exception as e:
                    print(f"处理第 {j} 个图像时出错: {str(e)}")
                    continue

        # 保存生成的文本到MAT文件
        self._save_generated_texts()
        print(f"图像转文本处理完成，共生成 {len(self.generated_texts)} 条文本描述")

    def process_text_to_image(self, start_idx=0, end_idx=None, batch_size=5):
        """
        批量处理文本到图像的转换（补全图像模态）

        Args:
            start_idx: 开始索引
            end_idx: 结束索引，None表示处理到最后
            batch_size: 批处理大小（不宜过大，避免显存不足）
        """
        num_samples = len(self.original_texts)
        end_idx = end_idx or num_samples

        print(f"开始处理文本转图像，范围: {start_idx} - {end_idx}，共 {end_idx - start_idx} 个样本")

        generator = torch.manual_seed(2029)

        # 创建进度条
        pbar = tqdm(range(start_idx, end_idx, batch_size), desc="文本转图像处理")

        for i in pbar:
            batch_end = min(i + batch_size, end_idx)

            for j in range(i, batch_end):
                try:
                    from hashlib import blake2b

                    # 读文本对应的图像路径
                    image_path = self.original_images[j].strip()
                    if not os.path.exists(image_path):
                        print(f"图像文件不存在: {image_path}，跳过该样本")
                        continue
                    image_name = os.path.basename(image_path)  # 获取图像名称

                    # 获取标签 coco nuswide 没有tags
                    # tags_str = self.construction_tags(image_path)
                    # user_msg = f"Tags: {tags_str}"
                    tags_str = None
                    user_msg = None

                    text = self.original_texts[j]
                    # text = 'A dog is running on the grass biting a purple frisbee'
                    text = str(text).strip()
                    if not text and not tags_str:
                        # print(f"第 {j} 个文本为空，跳过")
                        # continue
                        text = "grey background"

                    # ---- 2.1 缓存命中直接复用 ----
                    text_hash = blake2b(text.encode(), digest_size=8).hexdigest()
                    if text_hash in self._prompt_cache:
                        optimized_prompt = self._prompt_cache[text_hash]
                    else:
                        system_prompt = (
                            "You are a precision-oriented prompt engineer for cross-modal retrieval. "
                            "Your task is to generate a Stable Diffusion prompt that preserves core semantics, "
                            "ignores irrelevant information, and works with incomplete inputs (missing caption or tags).\n"
                            "Strict rules to follow:\n"
                            "1. **Noise Filtering**: First identify and discard any descriptions/tags unrelated to the core image content "
                            "(e.g., irrelevant attributes, redundant labels, off-topic terms).\n"
                            "2. **Handling Incompleteness**: "
                            "- If caption exists, use it as primary semantic source; "
                            # "- If tags exist but no caption, use tags to infer core content; "
                            "- If both exist, merge their relevant information (prioritize consistent details).\n"
                            "3. **Semantic Focus**: Must include [Main Subject] and [Key Attributes] (critical for cross-modal matching). "
                            "Avoid abstract concepts; focus on concrete, visualizable elements.\n"
                            "4. **Structure for SD**: [Main Subject], [Key Attributes (color/shape/action)], "
                            "[Relevant Environment (if any)], [Clear Lighting], [Photorealistic Detail] "
                            "(omit any section if no relevant info after filtering).\n"
                            "5. **Output**: ONLY the optimized prompt. No explanations, no extra text."
                        )

                        # 动态构造用户提示，明确标注缺失情况和噪声处理需求
                        user_prompt_parts = []
                        if text:  # text 对应 caption
                            user_prompt_parts.append(f"Caption: {text} (may contain irrelevant info)")
                        else:
                            user_prompt_parts.append("Caption: [MISSING]")

                        if user_msg:  # user_msg 对应 tags
                            user_prompt_parts.append(f"Tags: {user_msg} (may contain irrelevant tags)")
                        else:
                            user_prompt_parts.append("Tags: [MISSING]")

                        user_prompt = (
                                "\n".join(user_prompt_parts) +
                                "\nGenerate a prompt that: "
                                "1. Keeps ONLY content relevant to the core image; "
                                "2. Preserves key details for cross-modal matching; "
                                "3. Works well for image generation to enhance hash retrieval performance."
                        )

                        # ---- 2.3 构造对话 ----
                        messages = [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}
                        ]
                        templated = self.qwen_processor.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=True
                        )

                        inputs = self.qwen_processor(text=templated, return_tensors="pt").to(self.device)

                        # ---- 2.5 生成参数（调低温度 → 降低“胡言乱语”） ----
                        with torch.no_grad():
                            out = self.qwen_model.generate(
                                **inputs,
                                max_new_tokens=128,  # 足够描述，省显存
                                temperature=0.3,  # 比 0.7 更稳定
                                do_sample=True,
                                top_p=0.85,
                                repetition_penalty=1.05  # 避免重复形容词
                            )
                        optimized_prompt = self.qwen_processor.decode(
                            out[0][len(inputs.input_ids[0]):], skip_special_tokens=True
                        ).strip()

                        # ---- 2.6 简单后处理 ----
                        optimized_prompt = optimized_prompt.replace('"', '')  # 去掉可能自带引号
                        self._prompt_cache[text_hash] = optimized_prompt
                        # ===== 替换结束 =====

                    # 负面提示词，用于避免生成低质量图像
                    negative_prompt = ("blurry, low resolution, distorted, deformed, extra limbs, fused fingers, "
                                       "long neck, bad anatomy, ugly, duplicate, watermark, text, logo, signature, "
                                       "jpeg artifacts, oversaturated, grain, noise, cartoon, anime, sketch, "
                                       "monochrome, dull colors, low contrast, out of frame, cropped, cut off")

                    # 生成图像
                    with torch.no_grad():
                        image = self.sdxl_pipeline(
                            # prompt=text,
                            prompt=optimized_prompt,
                            negative_prompt=negative_prompt,
                            num_inference_steps=30,
                            generator=generator,
                            guidance_scale=7.5,
                            disable_progress_bar=True
                        ).images[0]

                    # 保存生成的图像
                    image_filename = f"generated_{image_name}"
                    generated_image_path = os.path.join(self.generated_data_paths["image_dir"], image_filename)
                    image.save(generated_image_path)

                    # 记录生成的图像路径
                    self.generated_image_paths.append(generated_image_path)

                    # 保存提示词信息
                    prompt_info = {
                        "index": j,
                        "original_text": text,
                        "optimized_prompt": optimized_prompt,
                        "negative_prompt": negative_prompt,
                        "generated_image_path": generated_image_path,
                        "parameters": {
                            "num_inference_steps": 30,
                            "guidance_scale": 7.5,
                        }
                    }

                    # prompt_info_path = os.path.splitext(image_path)[0] + "_prompt_info.json"
                    prompt_info_path = os.path.join(
                        os.path.dirname(generated_image_path),
                        'prompt_info',
                        os.path.basename(os.path.splitext(generated_image_path)[0]) + '_prompt_info.json'
                    )
                    with open(prompt_info_path, "w", encoding="utf-8") as f:
                        json.dump(prompt_info, f, ensure_ascii=False, indent=2)

                    # 更新进度条
                    pbar.set_postfix({"已处理": j - start_idx + 1, "剩余": end_idx - j - 1})

                except Exception as e:
                    print(f"处理第 {j} 个文本时出错: {str(e)}")
                    continue

        # 保存生成的图像路径到MAT文件
        self._save_generated_image_paths()
        print(f"文本转图像处理完成，共生成 {len(self.generated_image_paths)} 张图像")

    def _save_generated_texts(self):
        """将生成的文本保存到MAT文件"""
        try:
            # 转换为numpy数组以便保存为mat格式
            texts_array = np.array(self.generated_texts, dtype=np.str_)
            scio.savemat(
                self.generated_data_paths["text_captions"],
                {'caption': texts_array},
                do_compression=True
            )
            print(f"生成的文本已保存至: {self.generated_data_paths['text_captions']}")
        except Exception as e:
            print(f"保存生成的文本时出错: {str(e)}")

    def _save_generated_image_paths(self):
        """将生成的图像路径保存到MAT文件"""
        try:
            # 转换为numpy数组以便保存为mat格式
            paths_array = np.array(self.generated_image_paths, dtype=np.str_)
            scio.savemat(
                self.generated_data_paths["image_index"],
                {'index': paths_array},
                do_compression=True
            )
            print(f"生成的图像路径已保存至: {self.generated_data_paths['image_index']}")
        except Exception as e:
            print(f"保存生成的图像路径时出错: {str(e)}")

    def process_all_samples(self, mode="both", batch_size=10):
        """
        处理所有样本

        Args:
            mode: 处理模式，可选 "text"（使用文本生成）、"image"（使用图像生成）、"both"（两者都处理）
            batch_size: 批处理大小
        """
        total_samples = len(self.original_images)
        # total_samples = 10
        print(f"开始处理所有 {total_samples} 个样本，模式: {mode}")

        if mode in ["image", "both"]:
            try:
                print("开始处理图像到文本转换...")
                self.process_image_to_text(start_idx=0, end_idx=total_samples, batch_size=batch_size)
            except Exception as e:
                print(f"图像到文本处理出错: {str(e)}")

        if mode in ["text", "both"]:
            try:
                print("开始处理文本到图像转换...")
                self.process_text_to_image(start_idx=187238, end_idx=total_samples, batch_size=batch_size)
            except Exception as e:
                print(f"文本到图像处理出错: {str(e)}")

        print("所有样本处理完成！")


if __name__ == "__main__":
    # 模型路径，请替换为实际的模型存放路径
    QWEN_MODEL_PATH = "/home/lzx/MLLM_code/QWen/Qwen2.5-VL-7B-Instruct"
    SDXL_MODEL_PATH = "/home/lzx/dataSet/pre_train_model/stable-diffusion-xl-base-1.0"
    dataset = 'nuswide'
    device = 0

    # 初始化批量模态补全工具
    batch_processor = BatchModalCompletion(QWEN_MODEL_PATH, SDXL_MODEL_PATH, dataset, device)

    # both: 处理所有样本
    # image: process_image_to_text
    # text : process_text_to_image
    batch_processor.process_all_samples(mode="text", batch_size=10)  # 可以根据显存调整batch_size
