"""Project pixel-policy screen. This syntactic check is not a sandbox.

Native programs had no declaration requirement. Custom programs, including
the scene examples, retain their original pixels_off declaration. All
programs undergo the same conflict and call checks.
"""

NATIVE = {
    '982a7b918e431f6b175c5c890f5c005cd6ca83bd1b183bdec2953a0e32619ea8',
    'be70f6455ffcb88ff3de89602aec3111006629bb504c2b74effd998bdebb8a0f',
    'f2725a3a9a912a56c51956b40c2e553a78161b48a1c535f1bda2765a4d6ac476',
}
SCENES = {
    '0195b75b2a31cc96a927c6595833f5a3b82dbe7ea7bf10286ce8b3ad0e5e9c6b',
    '0990d4a54720657fa6e52a8891af0bc99bff47b24abdf50168a27bbedc0aa5fc',
    '257ca96d978638cf3dffc9634cb96854264562eb3e62adac431a6c6d1367180f',
    '430ea319e9d7017e8a41f7de97cd765e312dfc532712322e8333f96b6d475a8c',
    '737c20ebf7e823b1b968a2454ace97fb6b65eb6666bb8420159e9aad2870f74c',
    '7391d5335b52d952ab079b3638415336d356e56eba43bd0a13af91f660fba82d',
    '793b36d21e901c89b4ba1ba78e2e3e2c4d11112a89a14cab937d6bd2c97e0389',
    '8366267c4bb5058c93b909a6679822e10be62a89e4122835ae4344db0cc75697',
    '952b5bb675fdeaa9f3837db31e9520d27452cab455435ecba8c0c085e5afe6c7',
    'a11c17c578f48f0b5ceee233e55e2ef75cb18f329c091b3974e0facc6c12de3c',
    'a13ec872a95a72b62b5d88c98714289c023142d15e259e393bd1af5931eca567',
    'caf067ed7c7e9a2c4de51cea20e4207ad3e44cafcee9eedbb498c1905d90cf71',
    'ec35e9ba0fa81825d5087f22a076811006f9b9bb846029e09bd5ba04b187434f',
    'f93bc4de28bf60fa922c07203e9666a52e8eae3ca1793ce6ce6f1f0b90bb9058',
}


def pixels_check(code, req):
    import ast, hashlib, json
    j = json.loads(req)
    sha = hashlib.sha256(code.replace(b'\r\n', b'\n')).hexdigest()
    stock = sha in NATIVE
    scene = sha in SCENES
    if not stock and j.get('pixels_off') is not True:
        raise ValueError('Custom program requires pixels_off=true after review')
    if j.get('pixels_off',True) is not True or any(j.get(k) for k in ('code_as_pixels','pixel_writeback','pixel_edit','rewrite_pixels')):
        raise ValueError('conflicting declaration')
    tree=ast.parse(code)
    def name(f):
        if isinstance(f,ast.Name):return f.id
        if isinstance(f,ast.Attribute):return name(f.value)+'.'+f.attr
        return ''
    for node in ast.walk(tree):
        if not isinstance(node,ast.Call):continue
        f=name(node.func)
        if f in ('ImageDraw.Draw','PIL.ImageDraw.Draw','Image.composite','Image.blend','Image.alpha_composite','cv2.putText','cv2.rectangle','cv2.circle','cv2.fillPoly','cv2.line') or f.endswith(('.putpixel','.putdata','.paste','.alpha_composite')):
            raise ValueError('pixel write requires removal or read-only review outside sampler')
    return dict(native=stock, scene=scene, declared=j.get('pixels_off'), screen='static-only')
