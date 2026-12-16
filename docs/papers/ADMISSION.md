# 入库范围、版权边界与核查方法

## 1. 批准和实际范围

2026-12-16，用户确认：“已经审阅，同意入库；采纳入库候选清单的 A 和 B（包括 pdf）。”

- A：六份模型分析、共享 BOLD 说明、参数来源、证据索引、来源差异、BibTeX、书目及仓库阅读入口。
- B：下表八篇 PDF，均原样复制，不改 PDF 内容或版权页。
- 随文只保留必要小型证据。官方 notebook 保留 URL/哈希，不迁入全文或执行输出；其源单元阅读文件仍留在仓库外的原审阅包。
- C 排除项不入库：OCR、原页图片、作者 MAT、历史实验数据、环境/缓存、获取过程日志及开发脚本。

本次为本地文件入库，不包含 Git commit 或 push。以后提交/推送需要另行指令；此说明是本次事件记录，不是对未来仓库状态的持续断言。

## 2. 用户范围批准与第三方许可不是同一件事

| PDF | 本地入库决定 | 已核查的许可证据 | 尚需注意 |
|---|---|---|---|
| Koppe2019 | 已批准 | PDF p.1 写明 CC BY | 此处不补填未核实的许可版本；保留作者、DOI与归属 |
| Benozzo2024 | 已批准 | PDF p.1 写明 CC BY 4.0 | 保留归属和版本 |
| SanzLeon2013 | 已批准 | 文章末页写明 Creative Commons Attribution | 此处不补填未核实的许可版本 |
| Deco2013 | 已批准 | 原文作者版权；未核实仓库再分发许可 | 公开机构下载来源不等于再分发授权 |
| Deco2014 | 已批准 | 原文作者版权；未核实仓库再分发许可 | 同上 |
| WongWang2006 | 已批准 | Society for Neuroscience 版权；未核实再分发许可 | 大学教学下载来源不等于再分发授权 |
| WilsonCowan1972 | 已批准 | 未核实 CC 或仓库再分发许可 | 保留原有版权，不据私有仓库推断许可 |
| Friston2000 | 已批准 | Academic Press 版权；PDF 保留复制权利声明 | 用户范围批准不替代权利人授权 |

第三方 PDF 保持各自权利状态，不适用对其重新授予仓库代码 GPL-3.0 的解释。此表记录证据与未知项，不提供法律意见。当前没有新取得许可，也没有重新联网确认许可变化。

## 3. 迁移做了哪些调整

1. 六份分析、共享 BOLD 与参数来源保持科学内容；PLRNN 的“候选 PDF”链接标签改为“PDF”。
2. README 改为仓库入口；证据索引和来源说明不再声称“尚未批准”或“目录不存在”。
3. 书目保留论文信息、原文件 SHA-256、页数、来源 URL 和原许可证据；历史建议改名为 `review_recommendation`，新增实际 `admission_status`。`user_approved=true` 只指本次文件范围。
4. 去除不必要的服务器绝对路径，保留原文件的相对身份、哈希及公开版本定位；未复制原始输入数据。
5. 增加根 README 的论文入口；没有更改科学代码、配置、结果和原审阅包。

## 4. 不依赖科学环境的文件检查

在仓库根目录执行以下标准库检查，不加载生成器，不下载材料，不重演实验：

```bash
python3 - <<'PY'
from pathlib import Path
import hashlib, json
root = Path('docs/papers')
manifest = json.loads((root / 'PROVENANCE.json').read_text())
expected = {f['path'] for f in manifest['installed_files']} | {'PROVENANCE.json'}
actual = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
assert actual == expected, (expected - actual, actual - expected)
for f in manifest['installed_files']:
    p = root / f['path']
    assert p.stat().st_size == f['bytes'], str(p)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == f['sha256'], str(p)
papers = json.loads((root / 'bibliography.json').read_text())
assert len(papers) == 8 and all(p['user_approved'] for p in papers)
for paper in papers:
    assert hashlib.sha256((root / paper['pdf']).read_bytes()).hexdigest() == paper['sha256']
print('PASS: admitted files and eight original PDF identities')
PY
```

此清单不包含自己的哈希，避免循环；本次完整入库验收另外在仓库外保留了 PROVENANCE 的哈希、原输入保护检查及链接检查记录。清单变化应与正文修改一起审查，不是防篡改签名，也不代表论文科学结论被重新验证。
