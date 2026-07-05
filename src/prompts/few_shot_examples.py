"""Hardcoded few-shot example bank.

Examples are fixed (not drawn dynamically from train set) to prevent
data contamination. Each example is a short, synthetic C snippet chosen
to represent a distinct CWE category.
"""
from __future__ import annotations

from dataclasses import dataclass

_CWE_NAMES: dict[str, str] = {
    "CWE-787": "Out-of-bounds Write",
    "CWE-476": "NULL Pointer Dereference",
    "CWE-119": "Improper Restriction of Operations within the Bounds of a Memory Buffer",
    "CWE-89":  "SQL Injection",
    "CWE-190": "Integer Overflow or Wraparound",
}


@dataclass
class FewShotExample:
    code: str
    label: str        # "vulnerable" or "safe"
    cwe: str
    explanation: str

    def to_pipe_response(self) -> str:
        if self.label == "vulnerable":
            vuln = "YES"
            cwe_id = self.cwe or "N/A"
            cwe_name = _CWE_NAMES.get(self.cwe, self.cwe) if self.cwe else "N/A"
        else:
            vuln = "NO"
            cwe_id = "N/A"
            cwe_name = "N/A"
        return (
            f"vulnerability: {vuln} | vulnerability type: {cwe_id} | "
            f"vulnerability name: {cwe_name} | explanation: {self.explanation}"
        )


FEW_SHOT_BANK: list[FewShotExample] = [
    FewShotExample(
        code=(
            "void copy_data(char *dst, char *src, int len) {\n"
            "    memcpy(dst, src, len + 1);  /* off-by-one */\n"
            "}"
        ),
        label="vulnerable",
        cwe="CWE-787",
        explanation="Off-by-one in length argument writes one byte past the destination buffer.",
    ),
    FewShotExample(
        code=(
            "void copy_data(char *dst, char *src, int len, int dst_size) {\n"
            "    if (len >= dst_size) return;\n"
            "    memcpy(dst, src, len);\n"
            "}"
        ),
        label="safe",
        cwe="",
        explanation="Length is validated against destination size before copying.",
    ),
    FewShotExample(
        code=(
            "int get_value(struct node *n) {\n"
            "    return n->value;  /* n not checked for NULL */\n"
            "}"
        ),
        label="vulnerable",
        cwe="CWE-476",
        explanation="Pointer dereference without NULL check causes crash when n is NULL.",
    ),
    FewShotExample(
        code=(
            "int get_value(struct node *n) {\n"
            "    if (n == NULL) return -1;\n"
            "    return n->value;\n"
            "}"
        ),
        label="safe",
        cwe="",
        explanation="NULL pointer is checked before dereferencing.",
    ),
    FewShotExample(
        code=(
            "void process(char *input) {\n"
            "    char buf[64];\n"
            "    strcpy(buf, input);  /* unbounded copy */\n"
            "}"
        ),
        label="vulnerable",
        cwe="CWE-119",
        explanation="strcpy with no length limit causes stack buffer overflow for long input.",
    ),
    FewShotExample(
        code=(
            "void process(char *input) {\n"
            "    char buf[64];\n"
            "    strncpy(buf, input, sizeof(buf) - 1);\n"
            "    buf[sizeof(buf) - 1] = '\\0';\n"
            "}"
        ),
        label="safe",
        cwe="",
        explanation="strncpy with size limit and explicit null terminator prevents overflow.",
    ),
    FewShotExample(
        code=(
            "def get_user(db, user_id):\n"
            "    query = \"SELECT * FROM users WHERE id = \" + user_id\n"
            "    return db.execute(query)"
        ),
        label="vulnerable",
        cwe="CWE-89",
        explanation="String concatenation into SQL query allows injection via unsanitized user_id.",
    ),
    FewShotExample(
        code=(
            "def get_user(db, user_id):\n"
            "    return db.execute(\n"
            "        \"SELECT * FROM users WHERE id = ?\", (user_id,)\n"
            "    )"
        ),
        label="safe",
        cwe="",
        explanation="Parameterized query prevents SQL injection regardless of user_id content.",
    ),
    FewShotExample(
        code=(
            "size_t alloc_buffer(int count, int item_size) {\n"
            "    size_t total = count * item_size;  /* may wrap */\n"
            "    return malloc(total);\n"
            "}"
        ),
        label="vulnerable",
        cwe="CWE-190",
        explanation="Multiplying count by item_size can overflow size_t, causing under-allocation.",
    ),
    FewShotExample(
        code=(
            "size_t alloc_buffer(int count, int item_size) {\n"
            "    if (count <= 0 || item_size <= 0 ||\n"
            "        (size_t)count > SIZE_MAX / (size_t)item_size)\n"
            "        return NULL;\n"
            "    return malloc((size_t)count * (size_t)item_size);\n"
            "}"
        ),
        label="safe",
        cwe="",
        explanation="Overflow is checked before multiplication using SIZE_MAX division guard.",
    ),
]
