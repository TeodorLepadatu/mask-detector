# Turns the LaTeX report into the repository's README.md (GitHub Markdown).
# Run after compiling the report (the numbers of sections, figures and tables come from report.aux):
#     python docs/make_readme.py
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
FIGURES = DOCS / "figures"


def labels():
    numbers = {}
    for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", (DOCS / "report.aux").read_text(encoding="utf-8")):
        numbers[m.group(1)] = m.group(2)
    return numbers


LABELS = labels()


def group(s, i):
    # s[i] == "{": returns (content, index after the closing brace)
    depth, j = 0, i
    while True:
        if s[j] == "\\":
            j += 2
            continue
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1


def command(s, name, fmt):
    # replace \name{...} by fmt(content), handling nested braces
    out, i = [], 0
    key = "\\" + name + "{"
    while True:
        k = s.find(key, i)
        if k < 0:
            out.append(s[i:])
            return "".join(out)
        content, end = group(s, k + len(key) - 1)
        out.append(s[i:k] + fmt(content))
        i = end


SIMPLE_MATH = [("\\to", "\u2192"), ("\\pm", "\u00b1"), ("\\times", "\u00d7"), ("\\le", "\u2264"),
               ("\\tfrac14", "\u00bc"), ("\\tfrac15", "1/5"), ("\\tfrac12", "\u00bd"), ("\\cdot", "\u00b7"),
               ("\\%", "%"), ("\\,", "\u2009")]


def math(m):
    body = m.group(1)
    plain = body
    for a, b in SIMPLE_MATH:
        plain = plain.replace(a, b)
    plain = re.sub(r"\\mathbf\{([^}]*)\}", r"**\1**", plain)
    if "\\" not in plain and "^" not in plain and "_" not in plain and "{" not in plain:
        return plain.replace(" ", " ")
    return "$" + body + "$"


def inline(s):
    s = re.sub(r"(?<!\\)\$(.+?)(?<!\\)\$", math, s)
    s = command(s, "code", lambda c: "`" + c.replace("\\_", "_").replace("\\ldots", "...").replace("\\/", "/") + "`")
    s = re.sub(r"(~?)\\(?:eqref|ref)\{([^}]*)\}", lambda m: (" " if m.group(1) else "") + LABELS.get(m.group(2), "?"), s)
    s = command(s, "emph", lambda c: "*" + c + "*")
    s = command(s, "textit", lambda c: "*" + c + "*")
    s = command(s, "textbf", lambda c: "**" + c + "**")
    s = command(s, "best", lambda c: "**" + c + "**")
    s = command(s, "url", lambda c: f"<{c}>")
    s = s.replace("``", "\u201c").replace("''", "\u201d")
    s = s.replace("---", "\u2014").replace("--", "\u2013")
    s = s.replace("\\%", "%").replace("\\&", "&").replace("\\_", "_").replace("\\ldots", "\u2026")
    s = s.replace("\\,", "\u2009").replace("\\ ", " ").replace("\\@", "")
    s = re.sub(r"(?<!\\)~", " ", s)
    s = re.sub(r"\\(small|footnotesize|scriptsize|centering|noindent|smallskip)\b\s*", "", s)
    s = s.replace("\\\\", " ")
    return re.sub(r"\s+", " ", s).strip()


def image(name):
    stem = Path(name).stem
    for ext in (".png", ".jpg"):
        if (FIGURES / (stem + ext)).exists():
            return f"docs/figures/{stem}{ext}"
    return f"docs/figures/{name}"


def figure(block):
    images = [image(m) for m in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", block)]
    caption = ""
    k = block.rfind("\\caption{")
    if k >= 0:
        caption, _ = group(block, k + len("\\caption"))
    label = re.findall(r"\\label\{(fig:[^}]*)\}", block)
    number = re.sub(r"[a-z]$", "", LABELS.get(label[-1], "")) if label else ""
    out = "\n".join(f"![]({p})" for p in images)
    return f"{out}\n\n*Figure {number}: {inline(caption)}*" if number else f"{out}\n\n*{inline(caption)}*"


def table_rows(body):
    body = re.sub(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}",
                  lambda m: m.group(1).replace("\\\\", " "), body, flags=re.S)   # nested tabulars in cells
    body = re.sub(r"\\(toprule|midrule|bottomrule)", "", body)
    body = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", "", body)
    body = re.sub(r"\\setlength\{[^}]*\}\{[^}]*\}", "", body)
    rows = []
    for raw in re.split(r"\\\\", body):
        raw = raw.strip()
        if not raw:
            continue
        cells = []
        for cell in raw.split("&"):
            cell = cell.strip()
            m = re.match(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$", cell, re.S)
            if m:
                cells += [inline(m.group(2))] + [""] * (int(m.group(1)) - 1)
                continue
            m = re.match(r"\\multirow\{\d+\}\{[^}]*\}\{(.*)\}$", cell, re.S)
            cells.append(inline(m.group(1) if m else cell))
        rows.append(cells)
    return rows


def table(block):
    m = re.search(r"\\begin\{tabularx?\}(?:\{\\textwidth\})?\{", block)
    _, start = group(block, m.end() - 1)
    end = block.rfind("\\end{tabular")
    rows = table_rows(block[start:end])
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    md = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    md += ["| " + " | ".join(c.replace("|", "\\|") for c in r) + " |" for r in rows[1:]]
    caption = ""
    k = block.rfind("\\caption{")
    if k >= 0:
        caption, _ = group(block, k + len("\\caption"))
    label = re.findall(r"\\label\{(tab:[^}]*)\}", block)
    number = LABELS.get(label[-1], "") if label else ""
    return "\n".join(md) + (f"\n\n*Table {number}: {inline(caption)}*" if number else "")


def lists(text):
    out, stack = [], []
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith("\\begin{itemize}") or s.startswith("\\begin{enumerate}"):
            stack.append(["-", 0] if "itemize" in s else ["1.", 0])
            if len(stack) == 1:
                out.append("")
            continue
        if s.startswith("\\end{itemize}") or s.startswith("\\end{enumerate}"):
            stack.pop()
            out.append("")
            continue
        if stack and s.startswith("\\item"):
            kind = stack[-1]
            kind[1] += 1
            bullet = "-" if kind[0] == "-" else f"{kind[1]}."
            out.append("  " * (len(stack) - 1) + bullet + " " + s[len("\\item"):].strip())
        elif stack:
            out.append("  " * len(stack) + s)
        else:
            out.append(line)
    return "\n".join(out)


def convert(tex):
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    blocks = {}

    def stash(kind):
        def repl(m):
            key = f"@@{kind}{len(blocks)}@@"
            blocks[key] = figure(m.group(0)) if kind == "F" else table(m.group(0))
            return f"\n\n{key}\n\n"
        return repl

    tex = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", stash("F"), tex, flags=re.S)
    tex = re.sub(r"\\begin\{table\}.*?\\end\{table\}", stash("T"), tex, flags=re.S)
    # displayed blocks in the text (none expected after the rewrite, but keep them readable)
    tex = re.sub(r"\\begin\{center\}.*?\\end\{center\}", "", tex, flags=re.S)
    tex = re.sub(r"\\label\{[^}]*\}", "", tex)

    def section(m):
        level, title = m.group(1), m.group(2)
        return ("\n## " if level == "section" else "\n### ") + "{N}" + inline(title) + "\n"

    tex = re.sub(r"\\(section|subsection)\{([^}]*)\}", section, tex)
    tex = command(tex, "paragraph", lambda c: "\n**" + inline(c) + "** ")
    tex = lists(tex)
    # join wrapped lines into paragraphs, then apply the inline replacements
    paragraphs = []
    for p in re.split(r"\n\s*\n", tex):
        lines = [l for l in p.split("\n") if l.strip()]
        if not lines:
            continue
        if re.match(r"\s*(-|\d+\.)\s", lines[0]):
            merged, item = [], None
            for l in lines:
                if re.match(r"\s*(-|\d+\.)\s", l):
                    if item is not None:
                        merged.append(item)
                    item = l.rstrip()
                else:
                    item = (item + " " + l.strip()) if item is not None else l.strip()
            merged.append(item)
            paragraphs.append("\n".join(inline_keep_indent(x) for x in merged))
        elif lines[0].startswith("#"):
            paragraphs.append(lines[0] + ("\n\n" + inline(" ".join(lines[1:])) if len(lines) > 1 else ""))
        elif lines[0].startswith("@@"):
            paragraphs.append(lines[0])
        else:
            paragraphs.append(inline(" ".join(l.strip() for l in lines)))
    md = "\n\n".join(paragraphs)
    for key, value in blocks.items():
        md = md.replace(key, value)
    return md


def inline_keep_indent(line):
    m = re.match(r"(\s*)(-|\d+\.)\s(.*)", line)
    if not m:
        return inline(line) + "\n"            # text just before the list
    return m.group(1) + m.group(2) + " " + inline(m.group(3))


report = (DOCS / "report.tex").read_text(encoding="utf-8")
title = re.search(r"\\title\{(.*?)\}\s*\\author", report, re.S).group(1)
title_lines = [inline(re.sub(r"\\large", "", t)) for t in re.split(r"\\\\(?:\[[^\]]*\])?", title)]
abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", report, re.S).group(1)
author = inline(re.search(r"\\author\{([^\\}]*)", report).group(1))

parts = [f"# {title_lines[0]}", "*" + " ".join(title_lines[1:]) + "*", f"{author}. The full report, with the same "
         "content, is [`docs/report.pdf`](docs/report.pdf); this file is generated from its LaTeX sources by "
         "`docs/make_readme.py`.", "## Abstract", convert(abstract)]
section_number, subsection_number = 0, 0
contents = []
for name in re.findall(r"\\input\{(sections/[^}]*)\}", report):
    md = convert((DOCS / (name + ".tex")).read_text(encoding="utf-8"))
    lines = md.split("\n")
    for k, line in enumerate(lines):
        if line.startswith("## {N}"):
            section_number += 1
            subsection_number = 0
            text = line[len("## {N}"):]
            lines[k] = f"## {section_number}. {text}"
            contents.append(f"{section_number}. [{text}](#{re.sub(r'[^a-z0-9 -]', '', (str(section_number) + '. ' + text).lower()).replace(' ', '-')})")
        elif line.startswith("### {N}"):
            subsection_number += 1
            lines[k] = f"### {section_number}.{subsection_number} {line[len('### {N}'):]}"
    parts.append("\n".join(lines))
parts.insert(5, "## Contents\n\n" + "\n".join(contents))
text = "\n\n".join(parts) + "\n"
text = re.sub(r"\n{3,}", "\n\n", text)
(ROOT / "README.md").write_text(text, encoding="utf-8")
print(f"README.md: {len(text.split())} words, {text.count('![](')} images, {text.count('*Table ')} tables")
