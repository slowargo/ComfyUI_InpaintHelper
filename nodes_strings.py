"""字符串记忆节点，前端读写它历史记录的三条 API 路由，以及入队时记录字符串的 on_prompt 钩子。

路由和钩子都是 import 时注册的副作用，所以 __init__.py 里对本模块的导入不能因为
「看起来没用到 XXX_api」而删掉。
"""

import logging
import json
import os
import tempfile
import threading
import contextlib
from aiohttp import web
import folder_paths
from server import PromptServer
import re

logger = logging.getLogger(__name__)

# 历史文件的读改写都在这把锁里：on_prompt 钩子和三条路由跑在服务器线程，节点执行在 executor 线程，
# 不加锁时一边的写入会冲掉另一边刚做的修改（比如执行中点的 Pin），Windows 上读和 os.replace
# 撞在一起还会互相报共享冲突。
_history_lock = threading.Lock()


class RememberStrings:
    """
    Store input string to json. If the string has been remembered, move it to the top.
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "string": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "Input string"
                }),
                "store_file": ("STRING", {
                    "default": "remember_strings.json[output]",
                    "tooltip": "Store the string in this file in json format."
                }),
                "max_entries": ("INT", {
                    "default": 10,
                    "tooltip": "Maximum number of entries to store."
                }),
            },
            # 新控件只能加在末尾（控件值按位置序列化），optional 的控件排在 required 之后。放 optional 是为了
            # 之前保存的 API 格式 prompt、没刷新的旧页面不带这两个输入时仍能通过校验，按 append 运行。
            # mode 在前端选中历史条目、加载工作流时回到 append
            "optional": {
                "mode": (cls.MODES, {
                    "default": "append",
                    "tooltip": ("append: add the string to history (or move it to the top).\n"
                                "replace: overwrite the entry last picked from View History "
                                "(keeps its pin).\n"
                                "temp: for prompt tweaking. Overwrite a single \U0001f9ea draft "
                                "entry instead of adding one per run; pin it or run it in append "
                                "to keep it.\n"
                                "Picking an entry from View History or reloading the workflow "
                                "switches back to append."),
                }),
                # 前端隐藏；View History 选中时写入该条原文，replace 运行入队后更新为新内容
                "replace_target": ("STRING", {
                    "default": "",
                    "tooltip": "History entry that replace mode overwrites. Set by View History.",
                }),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    MODES = ["append", "replace", "temp"]

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("string",)

    FUNCTION = "remember_strings"
    CATEGORY = "Slowargo"

    def remember_strings(self, string, store_file, max_entries=10, mode="append", replace_target="",
                         prompt=None, unique_id=None):
        string = string.strip()

        if not string: return ("",)

        # 入队钩子已经记过的不再记：队列里排着多个 prompt 时，前一个执行时再记一遍会把已经被
        # 后一个 replace 覆盖掉的旧内容重新加回来。
        node = (prompt or {}).get(str(unique_id)) if unique_id is not None else None
        if node is None or _on_prompt_args(node.get("inputs", {})) is None:
            RememberStrings.remember(string, store_file, max_entries, mode, replace_target)
        return (string,)

    @staticmethod
    def remember(string, store_file, max_entries, mode="append", replace_target=None):
        # 读入已记忆列表，已记忆则移到顶部，否则添加到顶部，记录条数不超过 max_entries，之后保存回文件。
        # replace 模式先删掉 replace_target 这条（继承它的 pin），即用 string 覆盖它；temp 模式见 push_temp_entry。
        with _history_lock:
            try:
                file_path, stored_entries = RememberStrings.read_stored_strings(store_file)
            except (OSError, ValueError) as e:
                # 读不出来时不写：当成空列表保存会把整份历史覆盖掉，留着原文件还能手工修复。
                logger.error(f"[RememberStrings] Read error, history not updated ({store_file}): {e}")
                return
            before = list(stored_entries)
            if mode == "temp":
                final_entries = RememberStrings.push_temp_entry(stored_entries, string)
            else:
                final_entries = RememberStrings.push_entry(
                    stored_entries, string, max_entries, replace_target if mode == "replace" else None)
            # 同一个字符串连续运行时列表不变，跳过写入（每次写都要 fsync，入队时还在服务器线程上）
            if final_entries == before:
                return
            try:
                RememberStrings.save_stored_strings(file_path, final_entries)
            except OSError as e:
                logger.error(f"[RememberStrings] Save error: {e}")

    @staticmethod
    def push_temp_entry(stored_entries, string):
        # 调试提示词用：历史里只留一条 temp 草稿，每次 temp 运行覆盖它，不新增也不重排正式条目。
        # 草稿内容已经是正式条目时不再另存一份：pin/删除接口按内容匹配，同一内容只能出现一次。
        # 草稿转正：被 append/replace 记录时由 push_entry 重建成普通条目；在 View History 里 pin 它。
        entries = [item for item in stored_entries if not item.get("temp")]
        if not any(item["content"] == string for item in entries):
            entries.insert(0, {"content": string, "pinned": False, "temp": True})
        return entries

    @staticmethod
    def push_entry(stored_entries, string, max_entries, replace_target=None):
        is_pinned = False

        # 0. replace 模式：移除被覆盖的那条，pin 状态由新内容继承。找不到（没选过、已删除）
        #    就退化成普通追加，不会去覆盖别的条目。
        replace_target = (replace_target or "").strip()
        if replace_target and replace_target != string:
            target_entry = next((item for item in stored_entries if item["content"] == replace_target), None)
            if target_entry:
                is_pinned = target_entry.get("pinned", False)
                stored_entries.remove(target_entry)

        # 1. 查找当前字符串是否已存在
        existing_entry = next((item for item in stored_entries if item["content"] == string), None)

        if existing_entry:
            # 如果存在，先移除旧的（为了重新排序到顶端）；和被覆盖条目合并时任一 pinned 即保留
            is_pinned = is_pinned or existing_entry.get("pinned", False)
            stored_entries.remove(existing_entry)

        # 2. 插入到最前面
        new_entry = {"content": string, "pinned": is_pinned}
        stored_entries.insert(0, new_entry)

        # 3. 淘汰逻辑（只淘汰，不重排）
        # 文件里存的始终是「最近使用」顺序，Pinned 置顶交给读取端做视图变换，由 View History
        # 弹窗的 Pin to top 开关控制。条目没有时间戳字段，顺序就是唯一的时间信息，写入时按
        # pinned 重排会把它永久破坏：pin 再 unpin 之后，最旧的条目会留在列表最前面。
        # 我们需要保留所有 pinned=True 的，以及排在前面的非 pinned 条目，总数不超过 max_entries
        pinned_count = sum(1 for item in stored_entries if item.get("pinned") and not item.get("temp"))

        # 计算还能容纳多少个非置顶条目
        # 即使 pinned 很多，我们也至少保证总数逻辑或优先保证 pinned
        allowed_unpinned_count = max(0, max_entries - pinned_count)

        # 保序遍历：pinned 和 temp 草稿全留（草稿不占名额），非 pinned 只留最靠前（即最近使用）的若干条
        final_entries = []
        kept_unpinned = 0
        for item in stored_entries:
            if item.get("pinned") or item.get("temp"):
                final_entries.append(item)
            elif kept_unpinned < allowed_unpinned_count:
                final_entries.append(item)
                kept_unpinned += 1
        return final_entries

    @staticmethod
    def save_stored_strings(file_path, entries):
        # 先写同目录临时文件并 fsync，再 os.replace 原子替换：死机/断电时文件要么是旧内容要么是新内容，
        # 不会出现直接 open('w') 截断后没写完留下的空文件或半截 JSON。临时文件名唯一，
        # 因为 on_prompt 钩子和节点执行在不同线程，可能同时写同一个文件。
        dir_name = os.path.dirname(file_path)
        os.makedirs(dir_name, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=os.path.basename(file_path) + ".", suffix=".tmp", dir=dir_name)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(entries, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, file_path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
            raise

    @staticmethod
    def read_stored_strings(store_file):
        store_file = store_file.strip()
        # 使用正则表达式解析 store_file 格式，支持类似 "filename.json[output]" 的格式
        # 忽略文件名和 [ 之间的空格
        match = re.match(r"^(.+?)\s*\[([^\]]+)\]$", store_file)
        if match:
            file_name = match.group(1).strip()  # 提取文件名部分并去除空格
            folder_type = match.group(2).lower()  # 提取 [] 中的内容并转为小写

            base_dir = (folder_paths.get_input_directory() if folder_type == "input"
                        else folder_paths.get_output_directory())

            # logger.info(f"[RememberStrings] base_dir:{base_dir} file_name:{file_name}")

            file_path = os.path.join(base_dir, file_name)
        else:
            # 如果没有格式，默认放 output
            file_path = os.path.join(folder_paths.get_output_directory(), store_file)

        # 文件不存在返回空列表；存在但读不出或格式不对则抛 OSError/ValueError，由调用方决定不写回
        stored_entries = []
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if not isinstance(data, list):
                raise ValueError(f"{file_path} is not a JSON list")
            # 兼容老格式：如果读取到的是纯字符串，自动转为对象
            stored_entries = [
                item if isinstance(item, dict) else {"content": item, "pinned": False}
                for item in data
            ]

        # logger.info(f"[RememberStrings] file_path:{file_path}")
        return file_path, stored_entries


# 入队时就记录：默认的 RAM 缓存会保留多次运行的结果，从历史里选回一个旧字符串时节点命中缓存、
# remember_strings 根本不执行，顺序也就不会更新。用 IS_CHANGED 强制重跑又会连带下游（CLIP 编码等）
# 失效，所以改在这里处理。只处理三个输入都是字面值的节点；string 来自连线的情况仍靠节点执行时记录。
# 这一步在校验之前，所以校验失败的 prompt、以及没接到任何输出的 RememberStrings 节点也会被记录。
def _on_prompt_args(inputs):
    """入队时能记录的节点返回 remember() 的参数，否则 None（交给节点执行时记录）。"""
    string, store_file = inputs.get("string"), inputs.get("store_file")
    max_entries = inputs.get("max_entries", 10)
    if not (isinstance(string, str) and isinstance(store_file, str) and isinstance(max_entries, int)):
        return None
    mode = inputs.get("mode", "append")
    if mode not in RememberStrings.MODES:
        mode = "append"
    replace_target = inputs.get("replace_target")
    if not isinstance(replace_target, str):
        replace_target = None
    return string.strip(), store_file, max_entries, mode, replace_target


def remember_strings_on_prompt(json_data):
    for node in json_data.get("prompt", {}).values():
        if node.get("class_type") != "RememberStrings":
            continue
        args = _on_prompt_args(node.get("inputs", {}))
        if args and args[0]:
            RememberStrings.remember(*args)
    return json_data


# 热重载会重新执行本模块：先摘掉上一份同名钩子，避免每次重载多记一遍
_handlers = PromptServer.instance.on_prompt_handlers
_handlers[:] = [h for h in _handlers if (getattr(h, "__module__", None), getattr(h, "__qualname__", None))
                != (__name__, remember_strings_on_prompt.__qualname__)]
PromptServer.instance.add_on_prompt_handler(remember_strings_on_prompt)


# 获取历史记录接口
@PromptServer.instance.routes.get("/slowargo_api/get_string_history")
async def get_string_history_api(request):
    store_file = request.query.get("store_file", "")
    try:
        with _history_lock:
            _, stored_entries = RememberStrings.read_stored_strings(store_file)
    except (OSError, ValueError) as e:
        logger.error(f"[RememberStrings] Read error ({store_file}): {e}")
        return web.json_response({"error": str(e)}, status=500)
    return web.json_response({"entries": stored_entries})


# Toggle Pin 接口 (修改返回值为最新列表)
@PromptServer.instance.routes.post("/slowargo_api/toggle_string_history_pin")
async def toggle_string_history_pin_api(request):
    json_data = await request.json()
    content = json_data.get("content")
    store_file = json_data.get("store_file")

    try:
        with _history_lock:
            file_path, stored_entries = RememberStrings.read_stored_strings(store_file)

            for entry in stored_entries:
                if entry["content"] == content:
                    # pin temp 草稿 = 留下它：转成普通的 pinned 条目，下次 temp 运行不再覆盖
                    if entry.pop("temp", False):
                        entry["pinned"] = True
                    else:
                        entry["pinned"] = not entry.get("pinned", False)
                    break

            # 不重排：Pin 只翻转一个布尔值，文件顺序保持「最近使用」不变，置顶由前端视图变换负责。
            # 这样 pin / unpin 是完全可逆的，不会像重排那样丢掉条目的新旧信息。
            RememberStrings.save_stored_strings(file_path, stored_entries)
    except (OSError, ValueError) as e:
        logger.error(f"[RememberStrings] Toggle pin error ({store_file}): {e}")
        return web.json_response({"error": str(e)}, status=500)

    return web.json_response({"entries": stored_entries})


# 3. 删除记录接口
@PromptServer.instance.routes.post("/slowargo_api/delete_string_history")
async def delete_entry_api(request):
    json_data = await request.json()
    content = json_data.get("content")
    store_file = json_data.get("store_file")

    try:
        with _history_lock:
            file_path, stored_entries = RememberStrings.read_stored_strings(store_file)

            # 过滤掉匹配的内容
            initial_count = len(stored_entries)
            stored_entries = [entry for entry in stored_entries if entry["content"] != content]

            # 只有在确实删除了内容时才写入文件；保存失败返回 500，前端弹窗，不再显示一个没存下来的删除
            if len(stored_entries) < initial_count:
                RememberStrings.save_stored_strings(file_path, stored_entries)
    except (OSError, ValueError) as e:
        logger.error(f"[RememberStrings] Delete error ({store_file}): {e}")
        return web.json_response({"error": str(e)}, status=500)

    return web.json_response({"entries": stored_entries})
