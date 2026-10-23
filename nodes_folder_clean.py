"""按规则清理 input/output 目录：每条规则只保留最新 N 个，其余移进 _trash 或直接删除。

规则语法沿用 LoadRecentImagePlusV1 的 watch_folders，多加了通配符：

    <目录通配/文件名通配> [保留数][input|output]; ...

    clipspace-* [30][input]          最近 30 次 mask editor 保存（4 个文件一组）
    ComfyUI_*.png [200][output]      output 根层的 png 留 200 个
    *-todo/*.png [50][output]        每个 *-todo 目录各留 50 个

- 最后一段是文件名通配，前面每段是一层目录（可带通配，不递归、不支持 **）。不区分大小写，
  字面量 [ 写成 [[]。
- 一个文件只归第一条匹配它的规则，后面的规则看不到它。
- mask editor 每次保存写 clipspace-{mask,paint,painted,painted-masked}-N.png 四个文件，
  前端靠同一个 N 互相找。所以这四个按 N 整组保留或整组清理，排序也用 N（毫秒时间戳），
  不用各自略有先后的 mtime——按文件截断会在边界留下残组，Reload 时 404。

路由是 import 时注册的副作用，__init__.py 里对本模块的导入不能删。
"""

import asyncio
import datetime
import fnmatch
import logging
import os
import re
import shutil
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from aiohttp import web
import folder_paths
from server import PromptServer

from .nodes_image_io import _recent_dir_cache

logger = logging.getLogger(__name__)

TRASH_DIR = "_trash"
ACTIONS = ["move_to_trash", "delete"]
DEFAULT_RULES = "clipspace-* [30][input]"

# 后缀先收紧到 [数字][字母]，`x[1] [5][input]` 这种文件名里带方括号的才能回溯到正确的位置
_RULE_RE = re.compile(r"^(.*?)\s*\[(\d+)\]\[([A-Za-z]+)\]$")
_GLOB_RE = re.compile(r"[*?\[]")
_CLIPSPACE_RE = re.compile(r"^clipspace-(?:mask|paint|painted|painted-masked)-(\d+)\.png$", re.IGNORECASE)
_TRASH_DAY_RE = re.compile(r"^\d{8}$")
# 根层只由这些字符组成的文件名通配等于「全部」，配保留数 0 就是清空整个根目录
_MATCH_ALL_RE = re.compile(r"^[*?.]+$")


def _roots():
    return {"input": Path(folder_paths.get_input_directory()), "output": Path(folder_paths.get_output_directory())}


@dataclass
class CleanRule:
    text: str
    dir_parts: list
    file_glob: str
    keep: int
    root: str


@dataclass(eq=False)
class _Unit:
    """一起保留或一起清理的文件：普通文件一个一组，clipspace 按 N 四个一组。eq=False 让它按身份进 set。"""
    sort_key: tuple
    files: list = field(default_factory=list)  # [(path, size, mtime_ns)]


def _match(name, pattern):
    # fnmatch.fnmatch 只在 Windows 上忽略大小写，这里统一自己转小写
    return fnmatch.fnmatchcase(name.lower(), pattern.lower())


def _skip_entry(name):
    return name.startswith(".") or name.rstrip(" .").lower() == TRASH_DIR


def parse_clean_rules(text):
    """解析规则文本，任何一条不合法都整体报错：清理是不可逆的，不能跳过坏规则继续执行剩下的。"""
    rules = []
    roots = _roots()
    for item in re.split(r"[;\n]", str(text or "")):
        item = item.strip()
        if not item:
            continue
        match = _RULE_RE.match(item)
        if not match:
            raise ValueError(f"Invalid rule (expected `pattern [keep][input|output]`): {item}")
        pattern, keep, root = match.group(1).strip(), int(match.group(2)), match.group(3).lower()
        if root not in roots:
            raise ValueError(f"Unknown root `{root}` (only input/output): {item}")
        parts = [p for p in pattern.replace("\\", "/").split("/") if p]
        if not parts:
            raise ValueError(f"Empty pattern: {item}")
        if pattern.startswith(("/", "\\")) or ":" in parts[0]:
            raise ValueError(f"Pattern must be relative to the root: {item}")
        for part in parts:
            # Windows 打开路径时会去掉段尾的点和空格，`_trash.`、`.. ` 也得拦住
            name = part.rstrip(" .").lower()
            if not name or name == TRASH_DIR or part.startswith(".") or "**" in part:
                raise ValueError(f"Pattern may not contain `{part}`: {item}")
        if len(parts) == 1 and keep == 0 and _MATCH_ALL_RE.match(parts[0]):
            raise ValueError(f"Refusing to clean every file in the {root} root: {item}")
        rules.append(CleanRule(item, parts[:-1], parts[-1], keep, root))
    if not rules:
        raise ValueError("No rules.")
    return rules


def _expand_dirs(root, dir_parts):
    dirs = [root]
    for part in dir_parts:
        next_dirs = []
        for parent in dirs:
            if _GLOB_RE.search(part):
                try:
                    with os.scandir(parent) as it:
                        next_dirs += [Path(e.path) for e in it
                                      if not _skip_entry(e.name) and _match(e.name, part) and e.is_dir()]
                except OSError:
                    continue
            elif (parent / part).is_dir():
                next_dirs.append(parent / part)
        dirs = next_dirs
    # junction/符号链接可能指到根目录外面，按真实路径再确认一次
    real_root = Path(os.path.realpath(root))
    inside = []
    for d in dirs:
        if Path(os.path.realpath(d)).is_relative_to(real_root):
            inside.append(d)
        else:
            logger.warning(f"[FolderCleaner] skip {d}: resolves outside {root}")
    return inside


def _index_dir(directory):
    """[(文件名, 所属 _Unit)]，clipspace 四件套共享同一个 _Unit。"""
    entries = []
    groups = {}
    try:
        with os.scandir(directory) as it:
            for entry in it:
                if _skip_entry(entry.name) or not entry.is_file():
                    continue
                st = entry.stat()
                file = (Path(entry.path), st.st_size, st.st_mtime_ns)
                clip = _CLIPSPACE_RE.match(entry.name)
                if clip:
                    stamp = int(clip.group(1))
                    unit = groups.get(stamp)
                    if unit is None:
                        unit = groups[stamp] = _Unit((stamp / 1000, entry.name))
                else:
                    unit = _Unit((st.st_mtime_ns / 1e9, entry.name))
                unit.files.append(file)
                entries.append((entry.name, unit))
    except OSError as e:
        logger.warning(f"[FolderCleaner] cannot scan {directory}: {e}")
    return entries


def plan_folder_clean(rules_text):
    """算出要清理的文件，不动磁盘。

    返回 {"rules": [每条规则的统计], "units": [[(path, root, size, mtime_ns), ...]], "files": units 摊平}。
    units 保留分组，执行时整组成败，clipspace 四件套不会只清掉一部分。
    """
    rules = parse_clean_rules(rules_text)
    roots = _roots()
    indexes = {}
    claimed = set()
    units_to_clean = []
    stats = []
    for rule in rules:
        root = roots[rule.root]
        stat = {"rule": rule.text, "dirs": 0, "matched": 0, "clean": 0, "bytes": 0, "overlap": 0}
        for directory in _expand_dirs(root, rule.dir_parts):
            stat["dirs"] += 1
            key = os.path.normcase(os.path.realpath(directory))
            if key not in indexes:
                indexes[key] = _index_dir(directory)
            units = []
            seen = set()
            for name, unit in indexes[key]:
                if not _match(name, rule.file_glob):
                    continue
                if unit in claimed:
                    stat["overlap"] += 1
                elif unit not in seen:
                    seen.add(unit)
                    units.append(unit)
            # 匹配到组里任一个文件就认领整组，不会被后面的规则拆开
            claimed |= seen
            stat["matched"] += sum(len(u.files) for u in units)
            units.sort(key=lambda u: u.sort_key, reverse=True)
            for unit in units[rule.keep:]:
                units_to_clean.append([(path, root, size, mtime_ns) for path, size, mtime_ns in unit.files])
                stat["clean"] += len(unit.files)
                stat["bytes"] += sum(f[1] for f in unit.files)
        stats.append(stat)
    return {"rules": stats, "units": units_to_clean, "files": [f for u in units_to_clean for f in u]}


def _format_size(size):
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024


def format_clean_plan(plan, sample=10):
    lines = []
    for s in plan["rules"]:
        line = (f"{s['rule']}: {s['dirs']} dir(s), {s['matched']} matched, "
                f"clean {s['clean']} ({_format_size(s['bytes'])})")
        if s["overlap"]:
            line += f", {s['overlap']} already taken by earlier rules"
        lines.append(line)
    files = plan["files"]
    lines.append(f"Total: {len(files)} file(s), {_format_size(sum(f[2] for f in files))}")
    for path, root, _, _ in files[:sample]:
        lines.append(f"  {root.name}/{path.relative_to(root).as_posix()}")
    if len(files) > sample:
        lines.append(f"  ... and {len(files) - sample} more")
    return "\n".join(lines)


def _unique_path(path):
    if not path.exists():
        return path
    n = 1
    while True:
        candidate = path.with_name(f"{path.stem} ({n}){path.suffix}")
        if not candidate.exists():
            return candidate
        n += 1


def _count_files(path):
    return sum(len(files) for _, _, files in os.walk(path))


def purge_trash(keep_days):
    """删掉 _trash 里早于 keep_days 天的日期目录。按目录名的日期算，因为移进来的文件保留了原 mtime。"""
    if keep_days <= 0:
        return 0
    today = datetime.date.today()
    purged = 0
    for root in _roots().values():
        trash = root / TRASH_DIR
        try:
            with os.scandir(trash) as it:
                day_dirs = [e for e in it if e.is_dir() and _TRASH_DAY_RE.match(e.name)]
        except OSError:
            continue
        for entry in day_dirs:
            try:
                day = datetime.datetime.strptime(entry.name, "%Y%m%d").date()
            except ValueError:
                continue
            if (today - day).days > keep_days:
                before = _count_files(entry.path)
                shutil.rmtree(entry.path, ignore_errors=True)
                # 被占用的文件 rmtree 删不掉，只算真正删掉的
                purged += before - _count_files(entry.path)
    return purged


def _clean_unit(unit, action, day):
    """整组清理，任一文件失败就把已经挪走的挪回去，不留残组。

    move 用 os.rename 而不是 shutil.move：后者 rename 失败会退回 copy+unlink，unlink 再失败就在 _trash
    多出一份副本。_trash 和源文件在同一个根目录下，rename 足够。delete 也先在原目录改名占住整组，
    全部改名成功才真正删除——这一步同样能原子地回滚。
    """
    staged = []
    try:
        for path, root, _, _ in unit:
            if action == "delete":
                target = _unique_path(path.with_name(f".{path.name}.slowargo-delete"))
            else:
                target = _unique_path(root / TRASH_DIR / day / path.relative_to(root))
                target.parent.mkdir(parents=True, exist_ok=True)
            os.rename(path, target)
            staged.append((path, target))
    except OSError:
        for path, target in reversed(staged):
            try:
                os.rename(target, path)
            except OSError as e:
                logger.error(f"[FolderCleaner] could not restore {path} from {target}: {e}")
        raise
    if action == "delete":
        for path, target in staged:
            try:
                os.remove(target)
            except OSError as e:
                logger.warning(f"[FolderCleaner] {path} is gone but {target} could not be removed: {e}")


# 节点执行线程和 Clean Now 路由可能同时清理同一批文件，串行执行才能保证整组成败
_apply_lock = threading.Lock()


def apply_folder_clean(units, action, trash_keep_days):
    """执行清理。组里有文件的 mtime 和规划时不一样（规划之后被改写过）或已经不在了，整组跳过。"""
    if action not in ACTIONS:
        raise ValueError(f"Unknown action: {action}")
    with _apply_lock:
        return _apply_folder_clean(units, action, trash_keep_days)


def _apply_folder_clean(units, action, trash_keep_days):
    day = datetime.date.today().strftime("%Y%m%d")
    cleaned, freed, skipped, failed = 0, 0, 0, 0
    for unit in units:
        try:
            unchanged = all(os.stat(path).st_mtime_ns == mtime_ns for path, _, _, mtime_ns in unit)
        except OSError:
            unchanged = False
        if not unchanged:
            skipped += len(unit)
            continue
        try:
            _clean_unit(unit, action, day)
            cleaned += len(unit)
            freed += sum(f[2] for f in unit)
        except OSError as e:
            failed += len(unit)
            logger.warning(f"[FolderCleaner] {action} failed for {unit[0][0]} (group of {len(unit)}): {e}")
    purged = purge_trash(int(trash_keep_days or 0))
    # LoadRecentImage 的目录缓存按目录 mtime + 1 秒 TTL 判断新旧，这里直接作废，下一次列表就是清理后的
    _recent_dir_cache.clear()
    verb = "deleted" if action == "delete" else "moved to _trash"
    message = f"{cleaned} file(s) {verb} ({_format_size(freed)})"
    if skipped:
        message += f", {skipped} skipped (changed or gone)"
    if failed:
        message += f", {failed} failed (see log)"
    if purged:
        message += f", purged {purged} old file(s) from _trash"
    logger.info(f"[FolderCleaner] {message}")
    return {"cleaned": cleaned, "bytes": freed, "skipped": skipped, "failed": failed, "purged": purged,
            "message": message}


class FolderCleaner:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "rules": ("STRING", {
                    "default": DEFAULT_RULES,
                    "multiline": True,
                    "tooltip": (
                        "`pattern [keep][input|output]`, separated by `;` or new lines. The last path "
                        "segment is a file name glob, earlier segments are directories (globs allowed, "
                        "one level each). Case-insensitive. A file belongs to the first rule that "
                        "matches it. Mask editor clipspace-*-N.png files are kept or cleaned per save."
                    ),
                }),
                "action": (ACTIONS, {
                    "default": "move_to_trash",
                    "tooltip": "move_to_trash moves files to <root>/_trash/<date>/, delete removes them.",
                }),
                "auto_clean": ("BOOLEAN", {
                    "default": False,
                    "label_on": "Auto",
                    "label_off": "Manual",
                    "tooltip": (
                        "Auto cleans every time the node runs. Manual only previews when run; the "
                        "Clean button does the cleaning after a confirmation."
                    ),
                }),
                "trash_keep_days": ("INT", {
                    "default": 7,
                    "min": 0,
                    "max": 3650,
                    "tooltip": "When cleaning, also purge _trash days older than this. 0 never purges.",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("report", "count")
    DESCRIPTION = "Keep only the newest N files per rule in input/output; move the rest to _trash or delete."
    FUNCTION = "execute"
    CATEGORY = "Slowargo"
    OUTPUT_NODE = True

    def execute(self, rules, action, auto_clean, trash_keep_days):
        plan = plan_folder_clean(rules)
        report = format_clean_plan(plan)
        if not auto_clean:
            ui = {"report": report, "planned": len(plan["files"]), "cleaned": 0}
            return {"ui": {"folder_clean": [ui]}, "result": (report, len(plan["files"]))}
        result = apply_folder_clean(plan["units"], action, trash_keep_days)
        report = f"{result['message']}\n{report}"
        ui = {"report": report, "planned": len(plan["files"]), "cleaned": result["cleaned"]}
        return {"ui": {"folder_clean": [ui]}, "result": (report, result["cleaned"])}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # 结果取决于磁盘现状而不是输入，每次都要重跑
        return float("nan")


# Preview 给出的清单，Clean 时只处理「重新规划的结果 ∩ 用户确认过的清单」，避免确认之后新落进来的文件被一起清掉
_previews = {}
_previews_lock = threading.Lock()
_PREVIEW_LIMIT = 8


def _remember_preview(plan):
    token = uuid.uuid4().hex
    with _previews_lock:
        while len(_previews) >= _PREVIEW_LIMIT:
            _previews.pop(next(iter(_previews)))
        _previews[token] = {(str(f[0]), f[3]) for f in plan["files"]}
    return token


@PromptServer.instance.routes.post("/slowargo_api/folder_clean_preview")
async def folder_clean_preview_api(request):
    try:
        data = await request.json()
        plan = await asyncio.to_thread(plan_folder_clean, data.get("rules", ""))
        return web.json_response({
            "success": True,
            "token": _remember_preview(plan),
            "count": len(plan["files"]),
            "bytes": sum(f[2] for f in plan["files"]),
            "report": format_clean_plan(plan),
        })
    except ValueError as e:
        return web.json_response({"success": False, "error": str(e)}, status=400)
    except Exception as e:
        logger.error(f"Error in folder_clean_preview route: {e}")
        return web.json_response({"success": False, "error": str(e)}, status=500)


@PromptServer.instance.routes.post("/slowargo_api/folder_clean_run")
async def folder_clean_run_api(request):
    try:
        data = await request.json()
        with _previews_lock:
            confirmed = _previews.pop(data.get("token", ""), None)
        if confirmed is None:
            return web.json_response({"success": False, "error": "Preview expired, preview again."}, status=409)

        def run():
            plan = plan_folder_clean(data.get("rules", ""))
            units = [u for u in plan["units"] if all((str(f[0]), f[3]) in confirmed for f in u)]
            return apply_folder_clean(units, data.get("action", ""), data.get("trash_keep_days", 0))

        result = await asyncio.to_thread(run)
        return web.json_response({"success": True, **result})
    except ValueError as e:
        return web.json_response({"success": False, "error": str(e)}, status=400)
    except Exception as e:
        logger.error(f"Error in folder_clean_run route: {e}")
        return web.json_response({"success": False, "error": str(e)}, status=500)
