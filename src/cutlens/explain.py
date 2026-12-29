"""cutlens explain：紧凑话题参考（单主题 ≤1200 字符，主题列表 ≤800 字符）。"""

from __future__ import annotations

from typing import Any

MAX_TOPIC_CHARS = 1200
MAX_LIST_CHARS = 800

TOPICS: dict[str, dict[str, str]] = {
    "plan": {
        "summary": "剪辑计划字段与最小示例",
        "text": (
            "顶层：video(默认源路径/video_id，可省)；intent(一句意图)；"
            "style(lint 节奏风格: standard/full_clip/long_take)；"
            "fade_in/black_head/fade_out/black_tail(秒)；"
            "subtitles(SRT路径/cues数组/{file?,cues?,style?})。\n"
            "段 segments[]：video(可省)；start_t/end_t(秒)；reason(理由)；"
            "transition_after(素材id或重叠转场对象)；matte(目标串或对象)；"
            "effects([{type,start_t,end_t?,params}])。\n"
            "最小 plan.json：\n"
            '{"video":"v.mp4","intent":"开场","segments":'
            '[{"start_t":0,"end_t":2,"reason":"开场"}]}\n'
            "示例：cutlens lint plan.json --json；"
            "cutlens render plan.json --dry-run --json"
        ),
    },
    "fade": {
        "summary": "片头片尾淡入黑场字段与边界",
        "text": (
            "计划顶层字段（秒，仅 plan，不走 CLI）：\n"
            "fade_in：片头从黑淡入（画面+音频同步），默认 0。\n"
            "black_head：片头纯黑屏秒数，默认 0。\n"
            "fade_out：片尾淡出到黑（画面+音频同步），默认 0。\n"
            "black_tail：片尾纯黑屏秒数；fade_out>0 且未写 black_tail 时默认 0.5，否则 0。\n"
            "边界（lint R10）：都必须是非负有限数字；"
            "fade_in/fade_out ≤30s，black_head/black_tail ≤60s；负数或超界报 error。\n"
            "透明通道导出限制（matte background=transparent）："
            "只允许单段、.mov/.webm、无转场/effects/配乐，且 "
            "fade_in=black_head=fade_out=black_tail=0，违规在 dry-run/渲染报错（lint 不查）。"
        ),
    },
    "transitions": {
        "summary": "transition_after 转场对象与参数",
        "text": (
            "段字段 transition_after 两种写法：\n"
            "1) 字符串：转场素材 id（旧版插入转场，按 --transition-duration "
            "默认 1.0s 截取，缺素材警告跳过）。\n"
            "2) 对象（重叠转场，两段真实重叠，成片缩短）：\n"
            '{"overlap":0.5,"effect":"dissolve"}；overlap 秒数>0（或 duration 别名）；'
            '最后一段不能写；effect 可为字符串或 {"type":...,"params":{...}}，'
            "顶层其余键也作 effect 参数。\n"
            "effect 类型（别名：crossfade→dissolve、push→slide、shrink→shrink_swap）：\n"
            "dissolve：easing\n"
            "slide：direction、easing、shadow_px、shadow_strength、shadow_color、"
            "motion_blur(≤16)\n"
            "wipe：direction、easing、feather(0..1)\n"
            "shrink_swap：easing、min_scale、slot_span、arc、radius、shadow_*、"
            "rim_*、bg、vignette\n"
            "easing：linear/smoothstep/ease_in_out/ease_out/ease_in；"
            "direction：left/right/up/down。"
        ),
    },
    "mask_focus": {
        "summary": "段内蒙版聚焦参数与关键帧",
        "text": (
            '段 effects 内建效果：{"type":"mask_focus","start_t":0.0,"end_t":1.2,'
            '"params":{...}}；start_t/end_t 相对该段源入点秒数，end_t 可省（到段尾）。\n'
            "shape=circle(circle/ellipse/rect/rounded_rect/heart/text/image)；"
            "width=0.5(画布宽比例)；height(画布高比例，可选)；center=[0.5,0.5](0~1)；"
            "easing=smoothstep；radius(rounded_rect 圆角像素)。\n"
            "keyframes=[{t,width?,height?,center?,scale?}]（t 相对效果起点秒）；"
            "keyframe_mode=per_segment(默认)|global|continuous"
            "（别名 keyframe_easing，segment=per_segment）。\n"
            "fade_in/fade_out/feather 默认 0；outside_opacity=0.35、outside_color=#000000；"
            "halo_color=#ffc56b、halo_blur、halo_strength；"
            "rim_color=#ffd98a、rim_blur、rim_strength；"
            "pulse={amount:0.03,hz:1.6,phase:0}；invert=false；strength=1.0。\n"
            "shape=text 需 text，可配 font(相对计划目录)、font_size=140、line_spacing=0.08；"
            "shape=image 需 image(相对计划目录)。"
        ),
    },
    "planar_replace": {
        "summary": "透视贴图 track/色键跟踪参数",
        "text": (
            '段 effects 内建效果：{"type":"planar_replace","start_t":0,"end_t":2,'
            '"params":{...}}，把海报透视贴到四角四边形。\n'
            "必填：image(PNG/JPG，相对计划目录)。\n"
            "track：JSON 路径（相对计划目录）："
            '{"quads":{"<帧号>":[[x,y]×4]}} 或扁平 '
            '{"quads":{"<帧号>":[x1,y1,x2,y2,x3,y3,x4,y4]}}；'
            "键为效果局部帧号 idx=round(t*fps-0.5)+frame_offset；"
            "须凸四边形（不可凹陷/自交/共线），角点自动归一 TL→TR→BR→BL，缺帧透传。\n"
            "可选：expand=1.0(0<≤100)；feather=1.0；"
            "background(颜色或 [top,bottom] 渐变，默认透明)；"
            "fit=contain|cover|stretch；padding=0.02(0..0.45)；"
            "image_offset=[0,0]；frame_offset=0。\n"
            "省略 track 自动色键跟踪：key_color=#008000、hue_range=45、"
            "min_saturation=0.25、min_value=0.25、min_area_fraction=0.001、"
            "smooth_window=5；噪点(<min_area_fraction)视为未检出，缺帧插值/透传；"
            "保留 RGBA 透明度。"
        ),
    },
    "custom": {
        "summary": "自定义段特效插件接口与预览",
        "text": (
            "自定义段特效插件（段 effects 或重叠转场均可）：\n"
            '{"type":"custom","start_t":0,"end_t":1.5,"params":{"module":"myfx.py","callable":"apply","k":3}}\n'
            "start_t 相对段源入点秒，end_t 可省（到段尾）；params.module 必填，"
            "params.callable 选填默认 apply；module/callable 与其余键一并经 ctx[\"params\"] 传给回调"
            "（顶层多余键并入 params，顶层 params 优先）。\n"
            "module 解析：绝对路径或含 / 或 \\ 或 .py 后缀按文件，相对路径以计划目录 plan_dir 为基准；"
            "点号名先试 plan_dir/<a/b>.py 或包 __init__.py，再按已安装模块 import；文件按 mtime 缓存。\n"
            "段内回调 fn(frame, t, u, ctx) -> np.ndarray：frame 为画布尺寸 RGB uint8 (H,W,3)；"
            "t=(effect_frame_index+0.5)/fps（效果内秒），u=(li+0.5)/effect_frame_count（0~1）。\n"
            "ctx 键：width,height,fps,frame_count(段总帧),duration(效果秒),params,plan_dir,"
            "frame_index(段局部帧号),effect_frame_index,effect_frame_count,effect_index(0 基),"
            'effect_type="custom",segment_index(1 基),t,u。\n'
            "返回同尺寸 uint8 RGB numpy 数组（非 ndarray 会 np.asarray 转换）；dtype/尺寸不符或异常包装为 "
            "EffectError，可主动 raise EffectError 提示。\n"
            "重叠转场回调 fn(out_frame, in_frame, u, ctx)：ctx 另有 after_segment,before_segment，"
            "无 effect_index/effect_type/segment_index。\n"
            "lint 与 render --dry-run 加载模块校验 callable 存在，不调逐帧回调；"
            "渲染/预览执行本地 Python 代码，仅运行可信计划；段内不能同时写 matte。\n"
            "预览：cutlens preview plan.json --segment 1 --frames 48,300 --json"
            "（或 --count 6 --sheet pre.jpg），ctx 与正式渲染一致。"
        ),
    },
    "fxkit": {
        "summary": "自定义特效预设简写与 fxkit 起步",
        "text": (
            "段内预设简写：\n"
            '{"type":"custom","start_t":0,"end_t":1.5,"params":{"preset":"ripple","amplitude_px":12}}\n'
            "preset 解析为 module=cutlens.fxpresets、callable=预设名；不能与 module/callable 同写；"
            "其余键进 ctx[\"params\"]；未知预设报错并列出可选名；参数校验失败报错并列出可用参数。\n"
            "10 个预设（cutlens fx list 看默认值，--json 全量）："
            "ripple(center,amplitude_px,wavelength_px,speed_hz,chroma_px,shimmer,falloff,peak_t)；"
            "shake(amplitude_px,frequency_hz,seed,rotation_deg)；"
            "zoom_pulse(amount,cycles_hz,count,center,phase)；"
            "flash(color,strength,peak_t,attack,release,easing)；"
            "vignette(strength,radius,softness,color)；"
            "grain(strength,seed,colorful)；"
            "rgb_split(amount_px,direction)；"
            "glitch(intensity,seed,band_height_px,rgb_shift_px)；"
            "soft_glow(radius_px,strength,threshold)；"
            "chain(steps：非空[{preset,params?}] 顺序叠加，禁嵌套)。\n"
            'chain 示例：{"preset":"chain","steps":[{"preset":"zoom_pulse","params":{"count":2}},'
            '{"preset":"grain","params":{"strength":0.08}}]}\n'
            "fxkit 工具（from cutlens import fxkit）：easing/smoothstep/envelope、coords、"
            "sample_bilinear/remap/warp、shift/translate/scale、radial_weight/"
            "vignette_mask/linear_gradient、parse_color/blend_add/blend_screen、noise/to_uint8。\n"
            "工作流：cutlens fx list → fx new myfx.py [--preset ripple] → 写进 effects → "
            "preview plan.json --segment 1 --frames 48,300 --json。"
        ),
    },
    "music": {
        "summary": "render 配乐混音/替换/duck 选项",
        "text": (
            "render 配乐（仅 CLI，不改 plan）：\n"
            "--music <文件路径|工作区 music 素材 id>：混入 BGM；默认叠加原声。\n"
            "--music-replace：纯开关，只用 BGM 替换原声（与 --music-volume 同用音量仍生效）。\n"
            "--music-volume <倍率|auto>：默认 0.5；auto 用 ebur128 LUFS 对齐"
            "（叠加比原声低 8 LU，替换对齐 -16 LUFS）。\n"
            "--music-duck/--no-music-duck：按原声短时 RMS 包络生成 BGM 增益自动化"
            "（原声响时压低、安静处回升）；auto 时默认开，"
            "显式数值默认关；替换模式/原声无音轨自动跳过并记录。\n"
            "--music-duck-db <dB>：0..30，默认 8（0=不压低）。\n"
            "--target-lufs <-60..0>：终混响度目标 LUFS（默认关）；设置后按 ebur128 "
            "对齐目标 ±1 LU，真峰值限幅 ≤-1 dBTP（受限时可能达不到目标）；"
            "叠加/替换均生效，无音轨/静音自动跳过并记录。\n"
            "--music-fade-in 1.0 / --music-fade-out 1.5（锚定成片结尾）/ "
            "--music-start 0（源起点秒）。\n"
            "--snap-beats：剪点吸附节拍 ±80ms；有 --music 时吸配乐节拍"
            "（含 --music-start 偏移）。\n"
            "--audio-normalize/--no-audio-normalize：默认开，跨段响度对齐+接缝 50ms 淡。"
        ),
    },
    "qc": {
        "summary": "成片体检参数、EDL 与 audio_check",
        "text": (
            "cutlens qc VIDEO [-w ws] [选项]：本地只读体检（低清帧扫描+音频统计），默认零图。\n"
            "参数：--expected-edl <json>（数组=硬切秒，或 {duration?,cuts?}；"
            "含 parts 的 cuts.json 自动跳过 overlap/transition/black 边界与窗口，"
            "internal_cuts 按内部剪点核对，默认开启音频核对：成片逐段 vs 源音频同步/内容+黑场静音）；"
            "--expect-duration <秒>；--expect-cuts 2.0,5.5；--range START-END；"
            "--duration-tol 0.15；--cut-tol 0.10；--black-luma 12；--black-min-sec 0.20；"
            "--sheet-out <jpg>（仅异常时写图）；--only-hard-cuts（排除非硬切窗口/黑场边界）；"
            "--no-audio-check；--audio-lag-ms 40（容差毫秒，0=零容差）。\n"
            "输出：--json 一行 {schema_version,ok,verdict,issues,cuts,audio_check,duration,...}；"
            "verdict=pass|warn|fail；--brief 精简 JSON：ok,verdict,issues[{code,message}],"
            "audio_check{status,max_lag_ms,mismatches,skipped},"
            "cuts{expected,detected,missing,extra},duration_ok（无期望时长=null）；"
            "退出码 0 通过/warn、3 fail、1 输入错误。\n"
            "audio_check 形态：未给 --expected-edl 或无 parts → "
            "{enabled:false,status:\"skipped\",reason:\"no_parts\"}；--no-audio-check → "
            "同形 reason:\"disabled\"（仅 3 键 enabled,status,reason）；"
            "music.replace → enabled:true,status:\"skipped\",reason:\"music_replace\""
            "（segments 全记 music_replace、mismatches=[]、max_lag_ms=null），"
            "正常/无音轨（reason no_audio_track/audio_decode_failed）含 tolerance_ms,"
            "max_lag_ms,mismatch_corr_threshold,silence_dbfs,segments,mismatches,"
            "skipped,skipped_reasons,black。"
        ),
    },
    "subtitles": {
        "summary": "字幕文件/内联 cues 与样式",
        "text": (
            "plan.subtitles（别名 subtitle）：\n"
            "- SRT 路径字符串，或 cues 数组 [{start,end,text}]，"
            "或对象 {file?:路径|路径数组, cues?:[...], style?:{...}}；\n"
            "- 时间轴按成片秒；超时长截断并警告；上限 5000 条、单条 2000 字；"
            "SRT 支持 UTF-8/UTF-16/GB18030。\n"
            "style 键：font,size,color=#ffffff,outline_color=#000000,outline,shadow=0,"
            "shadow_color=#000000,shadow_opacity=0.6,position=bottom(bottom/top/center),"
            "margin_v,margin_h,line_height=1.25,box=false,box_color=#000000,"
            "box_opacity=0.55,bold=false。\n"
            "CLI：--subtitle <srt>（可重复）；内联 --subtitle-text/--subtitle-start/"
            "--subtitle-end（个数须相同，成片秒）；样式覆盖 --subtitle-font/"
            "--subtitle-size/--subtitle-color/--subtitle-outline-color/--subtitle-outline/"
            "--subtitle-shadow/--subtitle-position/--subtitle-margin-v/"
            "--subtitle-margin-h/--subtitle-box。"
        ),
    },
    "matte": {
        "summary": "抠蒙版/换背景/透明导出",
        "text": (
            "cutlens matte VIDEO_OR_IMAGE -w ws [选项]：视频生成缓存 alpha 蒙版"
            "（不自动下载/推理，render 只复用缓存）；图片 jpg/jpeg/png/webp/bmp "
            "直接输出 RGBA PNG。\n"
            "选项：--target/-t <目标>（可重复，省略=自动主体）；--exclude/-x <目标>；"
            "--out/-o/--image-out FILE（视频合成只留目标/换背景；图片输出 PNG）；"
            "--background/-b 颜色|图片|视频|transparent（默认 #000000）；"
            "--transparent（等价 background=transparent）；--feather PX；"
            "--outline PX；--outline-color（默认 #ffffff）；--ranges \"0-2,4-6\"；"
            "--hide \"1-2.5\"；--start/--end；--preview-video；--mask-out；"
            "--model auto|isnet；--device auto|dml|cpu；--force。\n"
            "plan 段字段 matte：目标字符串或 {target,targets,exclude,background,"
            "model,feather,outline,ranges,hide}。\n"
            "透明导出：--background transparent 或 --transparent 需 -o 且 .mov/.webm；"
            "透明成片仅支持单段 matte、无转场/effects/配乐，且 fade_in/black_head/"
            "fade_out/black_tail 全为 0。"
        ),
    },
    "repeats": {
        "summary": "重复画面扫描与跨段筛选",
        "text": (
            "cutlens repeats VIDEO -w ws 或 cutlens repeats --plan plan.json -w ws"
            "（二选一）：本地全量逐帧帧对重复扫描，0 模型调用。\n"
            "选项：--min-frames 2（--window 为弃用别名）；--frame-threshold 0.95；"
            "--threshold 0.985；--min-gap 1.0；--max-candidates 10；"
            "--sheet（高置信候选联系表，纯开关）；--only-cross-segment（仅 --plan，"
            "只报跨段候选）；--json；--quiet/-q。\n"
            "JSON 键：schema_version,ok,mode(video|plan),params,candidates,"
            "source_overlaps,stats,sheet_path,hint；plan 模式另有 plan,segment_count。\n"
            "候选共同键：index,frames,hit_frames,hit_ratio,all_hit,lag_s,"
            "mean_similarity,evidence_score,exact,kind,static,needs_llm_review；"
            "plan 候选另有 out_start_t,out_end_t,segment,left_segment,right_segment,"
            "within_segment,cross_segment；video 候选为 left_start_t/left_end_t/"
            "right_start_t/right_end_t 且段号 null。stats 含 frames,lags,comparisons,"
            "runs_total,runs_considered,candidates,clusters_merged,truncated,"
            "min_frames,elapsed_s，plan 模式另有 total_candidates,"
            "cross_segment_candidates,same_segment_candidates。"
        ),
    },
    "plan_diff": {
        "summary": "计划快照对比 delta 输出",
        "text": (
            "cutlens plan diff <plan.json> --against last -w ws："
            "新 plan 只与上次/指定快照比，只输出 delta。\n"
            "选项：--against last|<快照id或唯一前缀>；--summary（一行 delta 摘要）；"
            "--json；--fields。\n"
            "快照由 render / render --dry-run 自动保存，或 "
            "cutlens plan snapshot <plan.json> -w ws（同内容幂等）；"
            "cutlens plan snapshots -w ws 列出。\n"
            "JSON 键：schema_version,ok,against{snapshot,rev,created_at,source,"
            "source_plan},new{fingerprint,rev,segment_count,plan},changed,summary,"
            "counts,unchanged_count,unchanged_indexes,added,removed,modified,"
            "global,film。\n"
            "示例：cutlens plan diff plan.json --against last --json"
        ),
    },
    "fields": {
        "summary": "--fields 投影语法与模板",
        "text": (
            "--fields 仅 --json 生效：逗号分隔字段名，支持点路径"
            "（如 video_id,segments.start_t）；schema_version/ok 始终保留"
            "（--brief 精简 JSON 可能无 schema_version，仅保留 ok）；"
            "空字段/语法错误/字段不存在报 FIELDS_INVALID（退出码 2）。"
            "先 --brief 再投影：同时给 --json --brief --fields 时字段路径按 brief 精简后的键写。\n"
            "常用模板：\n"
            "render 预检：cutlens render plan.json --dry-run --json --brief "
            "--fields ok,expected_duration,fps,cuts_fixed,errors,warnings\n"
            "render 实渲：cutlens render plan.json -o out.mp4 --json --brief "
            "--fields ok,output,duration,fps,cuts_fixed,frame_mismatches,cuts_file\n"
            "qc：cutlens qc out.mp4 --json --brief --fields ok,verdict,issues,"
            "cuts.detected,audio_check.status\n"
            "lint：cutlens lint plan.json --json --brief --fields ok,errors,warnings,suppressed\n"
            "plan diff：cutlens plan diff plan.json --json --fields summary,changed,counts,modified\n"
            "repeats：cutlens repeats --plan plan.json -w ws --json "
            "--fields stats.cross_segment_candidates,candidates.index,candidates.cross_segment"
        ),
    },
}


def topic_names() -> list[str]:
    return list(TOPICS)


def topic_details() -> list[dict[str, str]]:
    return [
        {"name": name, "summary": item["summary"]}
        for name, item in TOPICS.items()
    ]


def get_topic(name: str) -> dict[str, Any] | None:
    key = (name or "").strip().lower()
    item = TOPICS.get(key)
    if item is None:
        return None
    return {"topic": key, "text": item["text"]}


def format_topic_list() -> str:
    lines = ["cutlens explain 可用主题（用法：cutlens explain <topic>；--json/--list）："]
    lines.extend(f"  {name}: {item['summary']}" for name, item in TOPICS.items())
    return "\n".join(lines)
