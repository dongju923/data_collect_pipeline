"""FineWeb-2의 마지막 다듬기 단계 (datatrove 0.10.1에서 옮김, Apache-2.0, LICENSE.datatrove).

필터를 통과한 문서에 인코딩 복구, 이메일·공개 IP 치환, 표 잔재("|"만 있는 줄) 제거를 차례로 적용한다.
"""

import ipaddress
import re

import ftfy
from ftfy import TextFixerConfig

# 인코딩만 고치고 표기는 건드리지 않는 FineWeb-2의 설정
FTFY = TextFixerConfig(unescape_html="auto", remove_terminal_escapes=True, fix_encoding=True, restore_byte_a0=True,
                       replace_lossy_sequences=True, decode_inconsistent_utf8=True, fix_c1_controls=True,
                       fix_latin_ligatures=False, fix_character_width=False, uncurl_quotes=False,
                       fix_line_breaks=False, fix_surrogates=True, remove_control_chars=True, normalization=None)
EMAIL = re.compile(
    r"\b[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+)*@(?:(?:[A-Za-z0-9](?:["
    r"A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?|\[(?:(?:25[0-5]|2[0-4][0-9]|["
    r"01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?|[A-Za-z0-9-]*[A-Za-z0-9]:)])")
IP = re.compile(r"(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)")
EMAIL_FAKE = ("email@example.com", "firstname.lastname@example.org")
IP_FAKE = ("22.214.171.124", "126.96.36.199", "188.8.131.52", "184.108.40.206", "220.127.116.11", "18.104.22.168")


def _cycle(pattern: re.Pattern, fakes: tuple[str, ...], text: str, keep=lambda s: False) -> str:
    i = 0

    def repl(m):
        nonlocal i
        if keep(m.group(0)):
            return m.group(0)
        i += 1
        return fakes[(i - 1) % len(fakes)]

    return pattern.sub(repl, text)


def _not_public_ip(s: str) -> bool:
    try:
        return not ipaddress.ip_address(s).is_global
    except ValueError:
        return True


def mask_pii(text: str) -> str:
    return _cycle(IP, IP_FAKE, _cycle(EMAIL, EMAIL_FAKE, text), keep=_not_public_ip)


def drop_pipe_lines(text: str) -> str:
    """"|"와 공백만 있는 줄을 없애고, 연속된 줄은 한 줄 띄움으로 바꾼다 (trafilatura의 표 잔재)."""
    out, removing = [], False
    for line in text.splitlines():
        is_pipe = line.strip() != "" and all(c in "| " for c in line)
        if is_pipe and not removing:
            out.append("\n")
            removing = True
        elif not is_pipe:
            out.append(line)
            removing = False
    return "\n".join(out)


def final_touches(text: str) -> str:
    return drop_pipe_lines(mask_pii(ftfy.fix_text(text, config=FTFY)))
