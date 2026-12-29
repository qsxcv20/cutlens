"""审美配方卡：把"好看"写成机器可执行的配方，无审美的 AI 只往里填空。

底线是 lint 规范（保证不出错），高线是配方模板（拔高好看度）。
配方=结构化参数：镜头时长曲线、转场偏好、开场钩子、卡点规则。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Recipe:
    name: str
    title: str
    use_case: str
    shot_sec: tuple[float, float]  # 单段镜头时长允许区间
    hook_sec: float  # 开场钩子最长秒数（第一段必须短、抓人）
    pace_sec: tuple[float, float]  # 信息变化间隔（每 N 秒要有新信息）
    transitions: dict[str, str] = field(default_factory=dict)  # 场景语义 → 手法
    default_transition: str = "hard_cut"
    fade_out_sec: float = 1.5
    max_stickers_per_min: float = 2.0
    beat_sync: bool = True
    tips: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "use_case": self.use_case,
            "shot_sec": list(self.shot_sec),
            "hook_sec": self.hook_sec,
            "pace_sec": list(self.pace_sec),
            "transitions": self.transitions,
            "default_transition": self.default_transition,
            "fade_out_sec": self.fade_out_sec,
            "max_stickers_per_min": self.max_stickers_per_min,
            "beat_sync": self.beat_sync,
            "tips": list(self.tips),
        }


BUILTIN_RECIPES: dict[str, Recipe] = {
    "high-energy": Recipe(
        name="high-energy",
        title="高燃卡点",
        use_case="混剪/预告/高燃集锦，情绪向上冲",
        shot_sec=(1.2, 3.5),
        hook_sec=3.0,
        pace_sec=(2.0, 5.0),
        transitions={
            "高能点": "闪白",
            "时空跳跃": "叠化",
            "章节收束": "渐隐黑",
        },
        default_transition="hard_cut",
        fade_out_sec=1.5,
        beat_sync=True,
        tips=(
            "开场 3 秒内必须给出最强画面",
            "剪点吸附节拍（卡点误差 ≤80ms）",
            "同景别不相邻硬切，动作切动作",
        ),
    ),
    "warm-story": Recipe(
        name="warm-story",
        title="温情叙事",
        use_case="剧情/人物/情感向短片，情绪缓缓推进",
        shot_sec=(2.5, 6.0),
        hook_sec=5.0,
        pace_sec=(4.0, 9.0),
        transitions={
            "情绪升华": "叠化",
            "回忆/插叙": "叠化",
            "章节收束": "渐隐黑",
        },
        default_transition="hard_cut",
        fade_out_sec=2.0,
        beat_sync=False,
        tips=(
            "对白按句边界剪，不追节拍",
            "留呼吸：静默 >1.2s 处可插空镜或短停顿",
            "结尾用渐隐黑收情绪",
        ),
    ),
    "long-take": Recipe(
        name="long-take",
        title="长镜叙事",
        use_case="长镜头/纪实/过程完整保留，8–15s 长段不判拖沓",
        shot_sec=(3.0, 20.0),
        hook_sec=20.0,
        pace_sec=(8.0, 20.0),
        transitions={
            "场景切换": "叠化",
            "章节收束": "渐隐黑",
        },
        default_transition="hard_cut",
        fade_out_sec=2.0,
        beat_sync=False,
        tips=(
            "长镜头保留完整过程，8–15s 是常态，只剪断裂处",
            "对白/动作按自然边界剪，不追节拍",
            "转场用叠化或渐隐黑，少用硬切碎段",
        ),
    ),
    "vlog-quick": Recipe(
        name="vlog-quick",
        title="Vlog 快剪",
        use_case="日常记录/探店/旅行，轻快不拖沓",
        shot_sec=(1.5, 4.0),
        hook_sec=3.0,
        pace_sec=(3.0, 6.0),
        transitions={
            "场景切换": "遮罩擦除",
            "趣味点": "弹出贴纸",
            "章节收束": "渐隐黑",
        },
        default_transition="hard_cut",
        fade_out_sec=1.2,
        max_stickers_per_min=3.0,
        beat_sync=True,
        tips=(
            "废片一律删（重复/低信息不留）",
            "贴纸只用在笑点和信息补充",
            "同场景不超过 3 段连续",
        ),
    ),
}


def get_recipe(name: str) -> Recipe:
    if name not in BUILTIN_RECIPES:
        raise KeyError(f"未知配方：{name}（可选 {sorted(BUILTIN_RECIPES)}）")
    return BUILTIN_RECIPES[name]


def list_recipes() -> list[Recipe]:
    return list(BUILTIN_RECIPES.values())


def recipe_director_block(recipe: Recipe) -> str:
    """给导演 AI 的填空规范（写 plan 时遵守）。"""
    lo, hi = recipe.shot_sec
    plo, phi = recipe.pace_sec
    trans = "；".join(f"{k}→{v}" for k, v in recipe.transitions.items()) or "（无）"
    tips = "\n".join(f"- {t}" for t in recipe.tips)
    return f"""## 剪辑配方：{recipe.title}（{recipe.name}）
用途：{recipe.use_case}
- 单段时长：{lo}~{hi}s；开场钩子 ≤{recipe.hook_sec}s；信息变化间隔 {plo}~{phi}s
- 默认转场：{recipe.default_transition}；语义转场：{trans}
- 结尾：fade_out {recipe.fade_out_sec}s + 短黑屏；贴纸 ≤{recipe.max_stickers_per_min} 个/分钟
- 卡点：{"开（剪点吸附节拍）" if recipe.beat_sync else "关（对白句边界优先）"}
要点：
{tips}
写 plan 时每段必须给 reason；只引用素材库转场 id，不自创特效。
plan.json 骨架：
{{"intent": "一句话意图", "fade_out": 1.5, "segments": [
  {{"video": "视频id或路径", "start_t": 0, "end_t": 2.5, "reason": "为什么留这段", "transition_after": "hard_cut 或素材id 或上表语义词"}}]}}"""
