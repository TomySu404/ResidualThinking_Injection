"""项目评测工具包 (prompt 拼接、答案抽取、正确性判定)。"""


def is_main_process() -> bool:
    """非分布式批跑场景下恒为 True。"""
    return True
