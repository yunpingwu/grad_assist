"""MinerU 在线解析客户端：上传、轮询、下载解压。

从旧 ``ingestion/nodes/split_contents.py`` 抽出，只处理 MinerU 协议与产物落盘；
PDF parser 依赖它，不依赖教材/章节/页码。保留旧的幂等与原子落盘语义：
目标目录已有 ``full.md`` 即跳过，下载先落 staging 再原子提交。
"""

from __future__ import annotations

import asyncio
import os
import shutil
import uuid
import zipfile
from pathlib import Path

import httpx

from app.engine.config import mineru_config
from app.engine.core import logger

# MinerU 单批最多 50 个文件；超过时由 parse_batch 自动分组。
MAX_BATCH_FILES = 50


class MineruError(RuntimeError):
    """MinerU 上传/轮询/下载失败。"""


class MineruClient:
    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = (base_url or mineru_config.url).rstrip("/")
        self.token = token or mineru_config.token
        self.timeout = timeout
        self._transport = transport

    def _headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json", "Authorization": f"Bearer {self.token}"}

    async def upload_and_poll(self, files: list[Path], max_retries: int = 2) -> list[str | None]:
        """上传并轮询，返回按 ``files`` 顺序的 full_zip_url；失败项为 None。"""
        url_map: dict[str, str] = {}
        remaining = list(files)

        async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as client:
            for attempt in range(max_retries + 1):
                if not remaining:
                    break

                files_info = [{"name": f.name, "data_id": str(uuid.uuid4())[:8]} for f in remaining]
                data = {"files": files_info, "model_version": "vlm"}
                logger.info(f"请求 MinerU 上传 URL，共 {len(remaining)} 个文件（第 {attempt + 1} 轮）")
                response = await client.post(
                    f"{self.base_url}/api/v4/file-urls/batch",
                    headers=self._headers(),
                    json=data,
                )
                response.raise_for_status()
                result = response.json()
                if result["code"] != 0:
                    raise MineruError(f"获取上传 URL 失败: {result['msg']}")

                batch_id = result["data"]["batch_id"]
                urls = result["data"]["file_urls"]
                for file_path, upload_url in zip(remaining, urls, strict=True):
                    with open(file_path, "rb") as fh:
                        put_response = await client.put(upload_url, content=fh.read())
                    if put_response.status_code != 200:
                        raise MineruError(f"上传失败: {file_path.name}, HTTP {put_response.status_code}")

                poll_url = f"{self.base_url}/api/v4/extract-results/batch/{batch_id}"
                start_time = asyncio.get_running_loop().time()
                while True:
                    if asyncio.get_running_loop().time() - start_time > 600:
                        raise MineruError(f"轮询超时，batch_id={batch_id}")
                    poll_response = await client.get(poll_url, headers=self._headers())
                    poll_response.raise_for_status()
                    poll_result = poll_response.json()
                    if poll_result["code"] != 0:
                        raise MineruError(f"查询解析结果失败: {poll_result['msg']}")

                    extract_results = poll_result["data"]["extract_result"]
                    running = [item for item in extract_results if item["state"] not in ("done", "failed")]
                    if running:
                        for item in running:
                            progress = item.get("extract_progress", {})
                            if progress:
                                logger.info(
                                    f"解析中: {item['file_name']}, 状态: {item['state']}, "
                                    f"进度: {progress.get('extracted_pages', '?')}/{progress.get('total_pages', '?')}"
                                )
                            else:
                                logger.info(f"解析中: {item['file_name']}, 状态: {item['state']}")
                        await asyncio.sleep(3)
                        continue

                    failed_names: list[str] = []
                    for item in extract_results:
                        if item["state"] == "done":
                            url_map[item["file_name"]] = item["full_zip_url"]
                            logger.info(f"解析完成: {item['file_name']}")
                        elif item["state"] == "failed":
                            failed_names.append(item["file_name"])
                            logger.error(f"解析失败: {item['file_name']}, 原因: {item.get('err_msg', '未知')}")
                    break

                if not failed_names:
                    break
                failed_set = set(failed_names)
                remaining = [file for file in remaining if file.name in failed_set]
                logger.warning(f"有 {len(failed_names)} 个解析失败，将重试（剩余次数 {max_retries - attempt}）")

        still_failed = [file.name for file in files if file.name not in url_map]
        if still_failed:
            logger.error(f"解析仍失败（已重试 {max_retries} 次），跳过: {still_failed}")
        return [url_map.get(file.name) for file in files]

    async def download_and_extract(
        self,
        zip_urls: list[str | None],
        output_dir: Path,
        names: list[str] | None = None,
    ) -> list[str]:
        """下载 zip 并解压到 ``output_dir/{name}/``；返回成功目录列表。"""
        if names is not None and len(names) != len(zip_urls):
            raise ValueError("names 长度必须与 zip_urls 一致")

        output_dir.mkdir(parents=True, exist_ok=True)
        extracted: list[str] = []

        async with httpx.AsyncClient(timeout=120.0, transport=self._transport) as client:
            for index, url in enumerate(zip_urls):
                if url is None:
                    continue
                name = names[index] if names else Path(url).stem
                extract_dir = output_dir / name

                if (extract_dir / "full.md").exists():
                    logger.info(f"跳过（已存在）: {extract_dir}")
                    extracted.append(str(extract_dir))
                    continue

                zip_tmp = output_dir / f".{name}.zip.part"
                staging = output_dir / f".{name}.tmp"
                shutil.rmtree(staging, ignore_errors=True)
                staging.mkdir(parents=True, exist_ok=True)
                zip_tmp.unlink(missing_ok=True)

                try:
                    response = await client.get(url)
                    response.raise_for_status()
                    zip_tmp.write_bytes(response.content)

                    with zipfile.ZipFile(zip_tmp, "r") as archive:
                        _check_zip_paths(archive, staging)
                        archive.extractall(staging)

                    if not (staging / "full.md").exists():
                        raise MineruError(f"解压结果缺少 full.md: {name}")

                    if extract_dir.exists():
                        shutil.rmtree(extract_dir)
                    os.replace(staging, extract_dir)
                except Exception:
                    shutil.rmtree(staging, ignore_errors=True)
                    raise
                finally:
                    zip_tmp.unlink(missing_ok=True)

                extracted.append(str(extract_dir))
                logger.info(f"完成: {extract_dir}")

        logger.info(f"全部下载解压完成，共 {len(extracted)} 个目录")
        return extracted

    async def parse_batch(
        self,
        files: list[Path],
        output_dir: Path,
        names: list[str] | None = None,
        max_retries: int = 2,
    ) -> list[str | None]:
        """上传 + 轮询 + 下载解压；返回与 ``files`` 对齐的产物目录，失败项 None。"""
        output_names = names or [file.stem for file in files]
        if len(output_names) != len(files):
            raise ValueError("names 长度必须与 files 一致")

        pending = [
            (file, name)
            for file, name in zip(files, output_names, strict=True)
            if not (output_dir / name / "full.md").exists()
        ]
        for group in _chunks(pending, MAX_BATCH_FILES):
            urls = await self.upload_and_poll([file for file, _ in group], max_retries=max_retries)
            await self.download_and_extract(urls, output_dir, names=[name for _, name in group])

        return [
            str(output_dir / name) if (output_dir / name / "full.md").exists() else None
            for name in output_names
        ]


def _chunks(items: list, size: int) -> list[list]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def _check_zip_paths(archive: zipfile.ZipFile, staging: Path) -> None:
    """拒绝 zip-slip：解压目标必须落在 staging 内。"""
    staging_root = staging.resolve()
    for member in archive.infolist():
        target = (staging / member.filename).resolve()
        if target != staging_root and staging_root not in target.parents:
            raise MineruError(f"压缩包包含非法路径: {member.filename}")
