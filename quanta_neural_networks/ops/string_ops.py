import re


def camel_case_to_snake_case(string: str) -> str:
    """
    Source:
    https://stackoverflow.com/questions/1175208/elegant-python-function-to-convert-camelcase-to-snake-case

    :param string:
    :return:
    """
    return re.sub(r"(?<!^)(?=[A-Z])", "_", string).lower()
