# -*- coding: utf-8 -*-

import abc
import datetime
import gc
import os
import random
import re
import subprocess
import sys
import traceback
from typing import Optional, Union

import cv2
import deepl
import discord
import requests
import torch
from diffusers import (
    StableDiffusionImg2ImgPipeline,
    StableDiffusionInpaintPipeline,
    StableDiffusionPipeline,
)
from diffusers.models import AutoencoderKL
from PIL import Image as IMG

# --- トークン (Tokens) ---
# ハードコーディングすんのほんまやめた方がいいと思う
DEEPL_TOKEN = "Your Auth Token"
DISCORD_TOKEN = "Your Auth Token"
HF_TOKEN = "Your Auth Token"

# モデルのパス指定
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "AnythingV3")
INPAINT_MODEL_PATH = os.path.join(BASE_DIR, "model", "AnythingV4inpaint")


SAVE_IMG_DIR = os.path.join(BASE_DIR, "save_img")
SAVE_I2I_DIR = os.path.join(BASE_DIR, "save_i2i")
SAVE_INPAINT_DIR = os.path.join(BASE_DIR, "save_inpaint")
DANBOORU_DIR = os.path.join(BASE_DIR, "danbooru")
SAVE_DANBOORU_DIR = os.path.join(DANBOORU_DIR, "save_danbooru")

# --- デフォルト設定 (Default Configurations) ---
DEFAULT_NEGATIVE_PROMPT = (
    "(lowres), (bad anatomy), (bad hands), (error), (missing fingers), "
    "(missing face), (multiple girl), multiple ears, extra digit, fewer digits, "
    "cropped, worst quality, low quality, normal quality, jpeg artifacts, "
    "blurry, ((((watermark)))), (((text)))"
)
PYTHON_EXECUTABLE_PATH = sys.executable  # venv環境のPython実行可能ファイルパスを自動取得

# --- 環境設定 (Environment Setup) ---
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # 使用するCUDAのIDを指定

# デバッグ情報の表示フラグ
DEBUG_INFO = True

def get_translation(text: str, translator: deepl.Translator) -> str:
    """
    DeepL APIを使用してテキストを英語に翻訳します。

    Args:
        text (str): 翻訳する日本語のテキスト。
        translator (deepl.Translator): DeepLのTranslatorインスタンス。

    Returns:
        str: 英語に翻訳されたテキスト。
    """
    try:
        result = translator.translate_text(text, target_lang="EN-US")
        return result.text  # type: ignore
    except deepl.DeepLException as e:
        print(f"DeepL translation error: {e}")
        return text  # 翻訳に失敗した場合は元のテキストを返す


def get_deepl_usage(translator: deepl.Translator) -> str:
    """
    DeepL APIの現在の使用量を取得します。

    Args:
        translator (deepl.Translator): DeepLのTranslatorインスタンス。

    Returns:
        str: API使用状況を示すメッセージ。
    """
    try:
        usage = translator.get_usage()
        msg = []
        if usage.character:
            msg.append(f"Character usage: {usage.character.count} of {usage.character.limit}")
        if usage.document:
            msg.append(f"Document usage: {usage.document.count} of {usage.document.limit}")
        if usage.any_limit_reached:
            msg.insert(0, "Translation limit reached.")
        return "\n".join(msg) if msg else "Usage data not available."
    except deepl.DeepLException as e:
        return f"Could not retrieve DeepL usage: {e}"


def scale_image_to_fit(image: cv2.Mat, max_width: int, max_height: int) -> cv2.Mat:
    """
    アスペクト比を維持したまま、指定された最大サイズに収まるように画像をリサイズします。

    Args:
        image (cv2.Mat): リサイズするOpenCV画像。
        max_width (int): 最大の幅。
        max_height (int): 最大の高さ。

    Returns:
        cv2.Mat: リサイズされたOpenCV画像。
    """
    h, w = image.shape[:2]
    aspect_ratio = w / h

    if max_width / max_height >= aspect_ratio:
        new_h = max_height
        new_w = round(new_h * aspect_ratio)
    else:
        new_w = max_width
        new_h = round(new_w / aspect_ratio)

    return cv2.resize(image, dsize=(new_w, new_h))


def delete_brackets(text: str) -> str:
    """
    文字列から括弧とその内部の文字列を再帰的に削除します。

    Args:
        text (str): 対象の文字列。

    Returns:
        str: 括弧が削除された文字列。
    """
    # 全角括弧に統一
    table = {"(": "（", ")": "）", "<": "＜", ">": "＞", "{": "｛", "}": "｝", "[": "［", "]": "］"}
    for k, v in table.items():
        text = text.replace(k, v)

    # 各種の括弧を正規表現で削除
    patterns = [
        r"（[^（）]*）", r"【[^【】]*】", r"＜[^＜＞]*＞", r"［[^［］]*］",
        r"「[^「」]*」", r"｛[^｛｝]*｝", r"〔[^〔〕]*〕", r"〈[^〈〉]*〉",
    ]

    original_text = text
    for pattern in patterns:
        text = re.sub(pattern, "", text)

    # 変更があった場合（入れ子の括弧が残っている可能性がある）は再帰的に呼び出す
    return delete_brackets(text) if text != original_text else text


def print_traceback():
    """現在の例外のトレースバックを整形してコンソールに出力します。"""
    exc_type, exc_value, exc_tb = sys.exc_info()
    tb_list = traceback.extract_tb(exc_tb)
    formatted_tb = traceback.format_list(tb_list)
    
    print("---- Traceback ----")
    print(f"{exc_type.__name__}: {exc_value}")
    for line in formatted_tb:
        cleaned_line = re.sub(r"\n\s*", " ", line.strip())
        print(cleaned_line)
    print("-------------------")


# ==============================================================================
# 画像生成クラス (Image Generation Classes)
# ==============================================================================

class BaseDiffusionGenerator(abc.ABC):
    """
    Stable Diffusionモデル操作の基底となる抽象クラス。

    このクラスは、各種Stable Diffusionパイプライン（T2I, I2I, Inpaint）に
    共通する初期化、画像保存、リソース解放のロジックを実装します。

    Attributes:
        pipe: Hugging Face Diffusersのパイプラインオブジェクト。
        device (str): 計算に使用するデバイス ('cuda' or 'cpu')。
    """

    def __init__(self, model_path: str, hf_token: str, device: str = "cuda"):
        """
        ジェネレータを初期化し、パイプラインをロードします。

        Args:
            model_path (str): ロードするモデルのローカルパスまたはHugging Faceリポジトリ名。
            hf_token (str): Hugging Faceの認証トークン。
            device (str): PyTorchが使用するデバイス。
        """
        self.device = device
        self.pipe = self._load_pipeline(model_path, hf_token)
        print(f"Pipeline {self.pipe.__class__.__name__} loaded for model: {model_path}")
        self.pipe.to(self.device)
        print(f"Pipeline moved to {self.device}.")

    @abc.abstractmethod
    def _load_pipeline(self, model_path: str, hf_token: str) -> Union[
        StableDiffusionPipeline,
        StableDiffusionImg2ImgPipeline,
        StableDiffusionInpaintPipeline
    ]:
        """
        具象クラスで実装されるパイプラインのロード処理。

        Args:
            model_path (str): ロードするモデルのパス。
            hf_token (str): Hugging Faceの認証トークン。

        Returns:
            Union[...]: 初期化されたDiffusersパイプラインインスタンス。
        """
        pass

    def _save_image(self, image: IMG.Image) -> str:
        """
        生成された画像をファイルに保存します。

        Args:
            image (IMG.Image): 保存するPillow画像オブジェクト。

        Returns:
            str: 保存された画像の絶対パス。
        """
        os.makedirs(SAVE_IMG_DIR, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S%f")[:-3]
        filename = f"image_{timestamp}.png"
        img_path = os.path.join(SAVE_IMG_DIR, filename)
        image.save(img_path)
        print(f"Image saved to: {img_path}")
        return img_path
    
    def _cleanup_gpu_memory(self):
        """GPUメモリを解放します。低VRAM環境で有効です。"""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class TextToImageGenerator(BaseDiffusionGenerator):
    """Text-to-Image (t2i) 生成を行うクラス。"""

    def _load_pipeline(self, model_path: str, hf_token: str) -> StableDiffusionPipeline:
        """StableDiffusionPipelineをロードします。"""
        return StableDiffusionPipeline.from_pretrained(
            pretrained_model_name_or_path=model_path,
            torch_dtype=torch.float16,  # float16でVRAM使用量を削減
            use_auth_token=hf_token,
            safety_checker=None,
            add_watermarker=False
        )

    def generate(
        self,
        prompt: str,
        negative_prompt: str,
        height: int,
        width: int,
        steps: int,
        scale: float,
        seed: int
    ) -> str:
        """
        テキストプロンプトから画像を生成します。

        Args:
            prompt (str): ポジティブプロンプト。
            negative_prompt (str): ネガティブプロンプト。
            height (int): 画像の高さ。
            width (int): 画像の幅。
            steps (int): 推論ステップ数。
            scale (float): ガイダンススケール (CFG Scale)。
            seed (int): 乱数シード。

        Returns:
            str: 生成された画像のファイルパス。
        """
        generator = torch.Generator(device=self.device).manual_seed(seed)
        with torch.autocast(self.device):
            image = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                num_inference_steps=steps,
                guidance_scale=scale,
                generator=generator,
            ).images[0]
        
        img_path = self._save_image(image)
        self._cleanup_gpu_memory()
        return img_path


class ImageToImageGenerator(BaseDiffusionGenerator):
    """Image-to-Image (i2i) 生成を行うクラス。"""
    
    def _load_pipeline(self, model_path: str, hf_token: str) -> StableDiffusionImg2ImgPipeline:
        """StableDiffusionImg2ImgPipelineをロードします。"""
        return StableDiffusionImg2ImgPipeline.from_pretrained(
            pretrained_model_name_or_path=model_path,
            torch_dtype=torch.float16,
            use_auth_token=hf_token,
            safety_checker=None,
            add_watermarker=False,
        )

    def generate(
        self,
        prompt: str,
        negative_prompt: str,
        image: IMG.Image,
        strength: float,
        steps: int,
        scale: float,
        seed: int
    ) -> str:
        """
        入力画像とプロンプトから新しい画像を生成します。

        Args:
            prompt (str): ポジティブプロンプト。
            negative_prompt (str): ネガティブプロンプト。
            image (IMG.Image): 入力となるPillow画像。
            strength (float): 元画像に加えるノイズの量 (0.0-1.0)。
            steps (int): 推論ステップ数。
            scale (float): ガイダンススケール (CFG Scale)。
            seed (int): 乱数シード。

        Returns:
            str: 生成された画像のファイルパス。
        """
        generator = torch.Generator(device=self.device).manual_seed(seed)
        with torch.autocast(self.device):
            generated_image = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=image,
                strength=strength,
                num_inference_steps=steps,
                guidance_scale=scale,
                generator=generator,
            ).images[0]
            
        img_path = self._save_image(generated_image)
        self._cleanup_gpu_memory()
        return img_path


class InpaintGenerator(BaseDiffusionGenerator):
    """インペインティングを行うクラス。"""
    
    def _load_pipeline(self, model_path: str, hf_token: str) -> StableDiffusionInpaintPipeline:
        """StableDiffusionInpaintPipelineをロードします。"""
        
        return StableDiffusionInpaintPipeline.from_pretrained(
            pretrained_model_name_or_path=model_path,
            torch_dtype=torch.float16,
            use_auth_token=hf_token,
            safety_checker=None,
            # vae=vae
        )

    def generate(
        self,
        prompt: str,
        negative_prompt: str,
        image: IMG.Image,
        mask_image: IMG.Image,
        steps: int,
        scale: float,
        seed: int
    ) -> str:
        """
        マスクされた領域をプロンプトに基づいて再描画します。

        Args:
            prompt (str): ポジティブプロンプト。
            negative_prompt (str): ネガティブプロンプト。
            image (IMG.Image): 入力となるPillow画像。
            mask_image (IMG.Image): マスク画像 (白が再描画領域)。
            steps (int): 推論ステップ数。
            scale (float): ガイダンススケール (CFG Scale)。
            seed (int): 乱数シード。

        Returns:
            str: 生成された画像のファイルパス。
        """
        generator = torch.Generator(device=self.device).manual_seed(seed)
        with torch.autocast(self.device):
            generated_image = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=image,
                mask_image=mask_image,
                num_inference_steps=steps,
                guidance_scale=scale,
                generator=generator,
            ).images[0]
            
        img_path = self._save_image(generated_image)
        self._cleanup_gpu_memory()
        return img_path

class BotConfig:
    """Botの動的な設定値を管理するクラス。"""
    def __init__(self):
        """設定値をデフォルトで初期化します。"""
        self.DEFAULT_HEIGHT = 560
        self.DEFAULT_WIDTH = 560
        self.DEFAULT_CFG_SCALE = 8.0
        self.DEFAULT_STEPS = 90
        self.reset()

    def reset(self):
        """全ての設定値をデフォルトに戻します。"""
        self.height = self.DEFAULT_HEIGHT
        self.width = self.DEFAULT_WIDTH
        self.cfg_scale = self.DEFAULT_CFG_SCALE
        self.steps = self.DEFAULT_STEPS
        print("Bot configuration has been reset to defaults.")



# メイン実行ブロック

if __name__ == "__main__":
    if DEBUG_INFO:
        print("--- Debug Information ---")
        print(f"Current Directory: {os.getcwd()}")
        print(f"Script Path: {os.path.abspath(__file__)}")
        print(f"PyTorch Version: {torch.__version__}")
        if torch.cuda.is_available():
            print(f"CUDA is available. Device Count: {torch.cuda.device_count()}")
            print(f"Device Name: {torch.cuda.get_device_name(0)}")
        else:
            print("CUDA is not available. Running on CPU.")
        print("-------------------------")


    try:
        translator = deepl.Translator(DEEPL_TOKEN)
        config = BotConfig()

        print("Loading models... This may take a few minutes.")
        t2i_generator = TextToImageGenerator(MODEL_PATH, HF_TOKEN)
        i2i_generator = ImageToImageGenerator(MODEL_PATH, HF_TOKEN)
        inpaint_generator = InpaintGenerator(INPAINT_MODEL_PATH, HF_TOKEN)
        print("All models loaded successfully.")

    except Exception as e:
        print(f"Fatal error during initialization: {e}")
        print_traceback()
        sys.exit(1)

    intents = discord.Intents.default()
    intents.message_content = True
    client = discord.Bot(intents=intents)


    @client.event
    async def on_ready():
        print(f"We have logged in as {client.user}")
        print(f"Bot is ready and operating on {len(client.guilds)} servers.")



    @client.command(name="gen", description="テキストから画像を生成します (Text-to-Image)")
    async def generation(
        ctx: discord.ApplicationContext,
        prompt: discord.Option(str, "画像に含めたい要素（日本語可）"),
        negative_prompt: discord.Option(str, "画像に含めたくない要素", required=False),
        seed: discord.Option(int, "シード値。同じ値を指定すると似た画像が生成されます。", required=False),
        guidance: discord.Option(float, "プロンプトへの忠実度 (CFG Scale)。7-12が一般的。", required=False),
    ):
        await ctx.defer()  # 応答に時間がかかることをDiscordに通知

        # パラメータの準備
        translated_prompt = get_translation(prompt, translator)
        final_negative_prompt = negative_prompt or DEFAULT_NEGATIVE_PROMPT
        final_seed = seed if seed is not None else random.randint(0, 2**32 - 1)
        final_guidance = guidance if guidance is not None else config.cfg_scale
        
        info_msg = (
            f"**リクエストを受付ました！**\n"
            f"**モード:** Text-to-Image\n"
            f"**プロンプト:** `{translated_prompt}`\n"
            f"**ネガティブ:** `{final_negative_prompt}`\n"
            f"**シード:** `{final_seed}`\n"
            f"**ガイダンス:** `{final_guidance}`\n"
            f"**ステップ数:** `{config.steps}`\n"
            f"**サイズ:** `{config.width}x{config.height}`\n"
            f"生成を開始します。しばらくお待ちください...:hourglass:"
        )
        await ctx.followup.send(info_msg)

        try:
            image_path = t2i_generator.generate(
                prompt=translated_prompt,
                negative_prompt=final_negative_prompt,
                seed=final_seed,
                height=config.height,
                width=config.width,
                steps=config.steps,
                scale=final_guidance,
            )
            await ctx.followup.send(content=f"{ctx.author.mention} 画像が完成しました！", file=discord.File(image_path))
        except Exception as e:
            print_traceback()
            await ctx.followup.send(f"エラーが発生しました: {e}\nしばらくしてからもう一度お試しください。")

    @client.command(name="gen_i2i", description="画像から画像を生成します (Image-to-Image)")
    async def generation_i2i(
        ctx: discord.ApplicationContext,
        picture: discord.Attachment,
        prompt: discord.Option(str, "画像に反映させたい要素（日本語可）"),
        negative_prompt: discord.Option(str, "画像に含めたくない要素", required=False),
        strength: discord.Option(float, "元画像の変化の強さ (0.0-1.0)", min_value=0.0, max_value=1.0, default=0.75),
        seed: discord.Option(int, "シード値", required=False),
        scale: discord.Option(float, "プロンプトへの忠実度", required=False),
    ):
        await ctx.defer()

        # パラメータ準備
        translated_prompt = get_translation(prompt, translator)
        final_negative_prompt = negative_prompt or DEFAULT_NEGATIVE_PROMPT
        final_seed = seed if seed is not None else random.randint(0, 2**32 - 1)
        final_scale = scale if scale is not None else config.cfg_scale

        info_msg = (
            f"**リクエストを受付ました！**\n"
            f"**モード:** Image-to-Image\n"
            f"**プロンプト:** `{translated_prompt}`\n"
            f"**変化の強さ:** `{strength}`\n"
            # ... 他の情報 ...
            f"画像をダウンロードして準備しています...:arrow_down:"
        )
        await ctx.followup.send(info_msg)

        try:
            # 画像のダウンロードと前処理
            os.makedirs(SAVE_I2I_DIR, exist_ok=True)
            image_path = os.path.join(SAVE_I2I_DIR, picture.filename)
            await picture.save(image_path)
            
            init_image = IMG.open(image_path).convert("RGB")
            # モデルの入力サイズに合わせてリサイズ (例: 512x512)
            init_image = init_image.resize((512, 512))

            generated_path = i2i_generator.generate(
                prompt=translated_prompt,
                negative_prompt=final_negative_prompt,
                image=init_image,
                strength=strength,
                steps=config.steps,
                scale=final_scale,
                seed=final_seed,
            )
            await ctx.followup.send(content=f"{ctx.author.mention} 画像が完成しました！", file=discord.File(generated_path))
        except Exception as e:
            print_traceback()
            await ctx.followup.send(f"エラーが発生しました: {e}\n画像の形式が正しいか確認してください。")

    @client.command(name="gen_inpaint", description="画像の一部を修正・再描画します (Inpainting)")
    async def generation_inpaint(
        ctx: discord.ApplicationContext,
        picture: discord.Attachment,
        mask_picture: discord.Attachment,
        prompt: str,
        negative_prompt: Optional[str] = None,
        seed: Optional[int] = None,
        scale: Optional[float] = None
    ):
        await ctx.defer()
        
        # パラメータ準備
        translated_prompt = get_translation(prompt, translator)
        final_negative_prompt = negative_prompt or DEFAULT_NEGATIVE_PROMPT
        final_seed = seed if seed is not None else random.randint(0, 2**32 - 1)
        final_scale = scale if scale is not None else config.cfg_scale
        
        await ctx.followup.send("Inpaintingリクエストを受付ました。画像を準備しています...")

        try:
            # 画像のダウンロードと前処理
            os.makedirs(SAVE_INPAINT_DIR, exist_ok=True)
            img_path = os.path.join(SAVE_INPAINT_DIR, picture.filename)
            mask_path = os.path.join(SAVE_INPAINT_DIR, mask_picture.filename)
            await picture.save(img_path)
            await mask_picture.save(mask_path)

            init_image = IMG.open(img_path).convert("RGB").resize((512, 512))
            mask_image = IMG.open(mask_path).convert("RGB").resize((512, 512))

            generated_path = inpaint_generator.generate(
                prompt=translated_prompt,
                negative_prompt=final_negative_prompt,
                image=init_image,
                mask_image=mask_image,
                steps=config.steps,
                scale=final_scale,
                seed=final_seed,
            )
            await ctx.followup.send(content=f"{ctx.author.mention} 画像が完成しました！", file=discord.File(generated_path))
        except Exception as e:
            print_traceback()
            await ctx.followup.send(f"エラーが発生しました: {e}\n元画像とマスク画像の形式・サイズを確認してください。")


    # --- 設定変更コマンド ---
    @client.command(name="config_set_height", description="生成画像のデフォルトの高さを設定します。")
    async def set_height(ctx: discord.ApplicationContext, height: discord.Option(int, "画像の高さ (8の倍数である必要があります)")):
        if height > 0 and height % 8 == 0:
            config.height = height
            await ctx.respond(f"デフォルトの高さを `{height}` に設定しました。")
        else:
            await ctx.respond(f"無効な値です。高さは8の倍数の正の整数で指定してください。現在の値: `{config.height}`")

    @client.command(name="config_set_width", description="生成画像のデフォルトの幅を設定します。")
    async def set_width(ctx: discord.ApplicationContext, width: discord.Option(int, "画像の幅 (8の倍数である必要があります)")):
        if width > 0 and width % 8 == 0:
            config.width = width
            await ctx.respond(f"デフォルトの幅を `{width}` に設定しました。")
        else:
            await ctx.respond(f"無効な値です。幅は8の倍数の正の整数で指定してください。現在の値: `{config.width}`")

    @client.command(name="config_set_steps", description="生成画像のデフォルトのステップ数を設定します。")
    async def set_steps(ctx: discord.ApplicationContext, steps: discord.Option(int, "ステップ数 (多いほど高品質だが時間がかかる)")):
        if 10 <= steps <= 150:
            config.steps = steps
            await ctx.respond(f"デフォルトのステップ数を `{steps}` に設定しました。")
        else:
            await ctx.respond(f"無効な値です。10から150の間で指定してください。現在の値: `{config.steps}`")
            
    @client.command(name="config_set_scale", description="デフォルトのガイダンススケール(CFG)を設定します。")
    async def set_scale(ctx: discord.ApplicationContext, scale: discord.Option(float, "CFGスケール (高いほどプロンプトに忠実)")):
        if 1.0 <= scale <= 30.0:
            config.cfg_scale = scale
            await ctx.respond(f"デフォルトのCFGスケールを `{scale}` に設定しました。")
        else:
            await ctx.respond(f"無効な値です。1.0から30.0の間で指定してください。現在の値: `{config.cfg_scale}`")

    @client.command(name="config_reset", description="すべての設定を初期値に戻します。")
    async def reset_config(ctx: discord.ApplicationContext):
        config.reset()
        await ctx.respond(
            "すべての設定をリセットしました。\n"
            f"- 高さ: `{config.height}`\n"
            f"- 幅: `{config.width}`\n"
            f"- ステップ数: `{config.steps}`\n"
            f"- CFGスケール: `{config.cfg_scale}`"
        )
        
    # --- ユーティリティコマンド ---
    @client.command(name="deepdanbooru", description="画像からタグを推定します (DeepDanbooru)。")
    async def deepdanbooru(ctx: discord.ApplicationContext, picture: discord.Attachment):
        await ctx.defer()
        
        try:
            os.makedirs(SAVE_DANBOORU_DIR, exist_ok=True)
            image_path = os.path.join(SAVE_DANBOORU_DIR, picture.filename)
            await picture.save(image_path)
            
            # 画像をリサイズ
            img = cv2.imread(image_path)
            resized_img = scale_image_to_fit(img, 512, 512)
            resized_path = os.path.join(SAVE_DANBOORU_DIR, f"resized_{picture.filename}")
            cv2.imwrite(resized_path, resized_img)

            await ctx.followup.send("画像を解析中です。少し時間がかかります...:mag:")
            
            # DeepDanbooruの実行
            # NOTE: deepdanbooruのプロジェクトパスは環境に合わせて修正が必要な場合があります。
            command = [
                PYTHON_EXECUTABLE_PATH, "-m", "deepdanbooru", "evaluate",
                resized_path, "--project-path", os.path.join(DANBOORU_DIR, "model"),
                "--allow-gpu"
            ]
            
            result = subprocess.check_output(command, encoding="UTF-8", cwd=DANBOORU_DIR)
            
            # 結果の整形
            tags = [line.split(') ')[1] for line in result.strip().split('\n') if ')' in line]
            prompt = ", ".join(tag.replace('_', ' ') for tag in tags)

            if len(prompt) > 1900: # Discordのメッセージ長制限
                prompt = prompt[:1900] + "..."
            
            await ctx.followup.send(f"**解析結果 (タグプロンプト):**\n```\n{prompt}\n```")

        except FileNotFoundError:
             await ctx.followup.send("エラー: DeepDanbooruの実行ファイルが見つかりません。パスを確認してください。")
        except subprocess.CalledProcessError as e:
            await ctx.followup.send(f"DeepDanbooruの実行中にエラーが発生しました。\n`{e}`")
        except Exception as e:
            print_traceback()
            await ctx.followup.send(f"予期せぬエラーが発生しました: {e}")

    client.run(DISCORD_TOKEN)
