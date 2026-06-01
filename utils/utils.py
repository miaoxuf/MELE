import re

import hydra


def filter_traceback(s):
    lines = s.split('\n')
    filtered_lines = []
    for i, line in enumerate(lines):
        if line.startswith('Traceback'):
            for j in range(i, len(lines)):
                if "Set the environment variable HYDRA_FULL_ERROR=1" in lines[j]:
                    break
                filtered_lines.append(lines[j])
            return '\n'.join(filtered_lines)
    return ''


def init_client(cfg):
    return hydra.utils.instantiate(cfg.llm_client)


def extract_code_from_generator(content):
    pattern_xml = r'<next_generation>(.*?)</next_generation>'
    xml_match = re.search(pattern_xml, content, re.DOTALL)
    if xml_match:
        return xml_match.group(1).strip()

    pattern_code = r'```python(.*?)```'
    code_match = re.search(pattern_code, content, re.DOTALL)
    if code_match:
        code_string = code_match.group(1).strip()
        if "np" in code_string and "import numpy as np" not in code_string:
            code_string = "import numpy as np\n" + code_string
        if "torch" in code_string and "import torch" not in code_string:
            code_string = "import torch\n" + code_string
        return code_string

    return None


def trim_thought_from_response(response: str):
    try:
        bracketed_texts = re.findall(r'\{.*?\}', response, flags=re.DOTALL)
        return bracketed_texts[0]
    except IndexError:
        return None
