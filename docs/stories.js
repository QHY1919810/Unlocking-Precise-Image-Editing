// All pairs are recorded development outputs. The English and Chinese captions condense the requests.
const scenes = [
  ["hangar", 40, "Biplane at dusk", "黄昏机库", "At dusk, outline the wings in cool light and reflect warm work lights on the metal. Keep the framing and lettering unchanged.", "把时间改到蓝调黄昏。让棚外余光勾出机翼轮廓，棚内检修灯在金属上投下暖色反光。保持机位和原有文字不变。"],
  ["cockpit", 49, "Banking over the fjord", "飞越峡湾", "Bank 30° right, roll back 20° left and pitch up 5°. Keep the camera fixed to the cockpit. Match the horizon in every window to the instruments.", "先右倾 30°，再向左回滚 20°，同时抬头 5°。相机固定在座舱内，各扇窗外的地平线和姿态仪要反映同一姿态。"],
  ["helicopter", 45, "Helicopter flyover", "直升机飞越", "Fly past the EAST / 07 skybridge and bank 20° left. Show the middle tank exploding in the center of the windshield, with a smoke trail from the right.", "飞过 EAST / 07 玻璃连廊后向左倾斜 20°。让中间的坦克在前窗正中央爆炸，尾烟从前窗右侧延伸至命中点。"],
  ["wave", 44, "A wave reaches the city", "海啸抵达街口", "Keep the hotel balcony view fixed. Show the surge flowing inland along the main road just as it reaches the seaward crosswalk at the second intersection.", "保持酒店阳台的机位。让海水沿主路连续涌入内陆，定格在水头刚触及第二个路口靠海一侧斑马线的瞬间。"],
  ["kowloon", 42, "Neon in Kowloon", "九龙霓虹", "On a clear, dry night, light every visible sign except the main signs for 金海茶餐廳 and 德安大藥房. Keep both readable in ambient light.", "改为晴朗干燥的夜晚。除「金海茶餐廳」和「德安大藥房」两块门头主招牌外，点亮所有可见招牌。两块熄灯的招牌仍需借环境光读清。"],
  ["park", 45, "Twenty years later", "停业二十年的游乐园", "Show the park after twenty years of closure. Remove visitors, merchandise and queue barriers, weather the rides and grow grass between the paving stones.", "呈现游乐园停业二十年后的样子。移走游客、商品和临时排队设施，给游乐设备添上海风侵蚀的痕迹，让砖缝长出青草。"],
  ["studio", 44, "Late-night broadcast", "深夜直播间", "Show a nighttime downpour on both live feeds but keep the replay in daylight. Change only the clock beside ON AIR to 23:08:45.", "让两路直播同步显示深夜暴雨，保留回放里的白天。只把 ON AIR 旁的当前时钟改为 23:08:45。"],
  ["station", 48, "Sunlight on the platform", "火车站的斜阳", "Bring low sunlight through the roof from the left. Cast long shadows from the steel arches across the dry platform. Keep clock and display readings unchanged.", "让低角度日光从左侧斜穿站顶，在干燥的站台上投下钢梁长影。保持站钟与屏幕上的读数不变。"],
  ["chess", 58, "One move, two boards", "一步棋，两块棋盘", "Light table one for a night final. Move the white knight from b1 to c3 on the board and the live display. Leave the other pieces and clocks unchanged.", "改为夜场决赛，集中照亮一号桌。白马从 b1 跳到 c3，同步更新实盘和转播屏。其余棋子和棋钟读数保持不变。"],
  ["orrery", 52, "A mechanical solar system", "机械天体仪", "Turn Earth 90° counterclockwise as seen from above. Move the other planets and Moon with the gears, keeping the base and camera fixed.", "从上方看，让地球绕太阳逆时针转过 90°。其他行星和月球按齿轮关系联动，底座和相机保持不动。"],
  ["concert", 44, "After the rain", "雨后的音乐厅", "Set the scene at night after rain. Reflect streetlights on the wet plaza and music stands faintly in the windows. Keep the stage dry.", "改为雨停后的夜晚。窗外湿广场映出路灯，玻璃上微微映出室内谱架，舞台地板保持干燥。"],
  ["rain", 49, "Rain on Rongan Street", "雨夜榕安街", "Show the street at night just after heavy rain. Let open shops cast reflections in puddles. Preserve vehicle positions, sign lettering and prices.", "改为大雨刚停的夜晚，路面积水映出仍在营业的店铺灯光。保留车辆位置、招牌文字和价格。"]
];
const trials = [
  ['001','camera-1','Lock the viewpoint','固定机位',
  'The window frames are in place, but the horizon is still level.', '窗框回到原位，窗外的地平线仍然水平。'],
  ['002','camera-2','Tilt the horizon','调整地平线',
  'The horizon now tilts about 10°. Both pitch readouts still show zero.', '地平线已有约 10° 的倾角，但两侧的俯仰角仍显示为零。'],
  ['014','camera-14','Update both displays','同步两块仪表',
  'Both displays now read 5° in cyan. Some strokes still show ghosting.', '两侧仪表已用青色显示 5°，少数字符的笔画仍有重影。'],
  ['103','cockpit-ours','Check the instruments','核对仪表与窗外视野',
  'The backup attitude indicator follows the bank more closely. A small difference remains.', '备用姿态仪的倾角更接近外部地平线，仍有小幅偏差。']
];
const measurements = [
  ['heart','Move the yellow heart','移动黄色心形','Shift the heart right by 15.23% of a 960 px canvas. Measure its horizontal centroid.','在 960 像素宽的画布上向右平移 15.23%，用黄色区域的水平质心测量位移。','146.208','146.000','Centroid shift','质心位移'],
  ['triangle','Narrow the triangle','缩窄黄色三角形','Scale the 197 px width to 47% of its original size while keeping the center fixed.','保持中心位置不变，把三角形从 197 像素宽缩至原宽度的 47%。','92.59','92','Measured width','测量宽度']
];
const citation = `@unpublished{qiu_precise_image_editing,
  author = {Haoyu Qiu},
  title  = {Unlocking Precise Image Editing in Diffusion Models},
  note   = {Research manuscript, Zhejiang University}
}`;
const about = [
  ['Each scene pairs a synthetic input with an image saved during development. Captions summarize each editing request. Some requests evolved during development, and some trials used human feedback.', '每组场景展示一张自制的合成输入图和一张开发过程中保存的编辑图。图下文字概述每组实验的编辑指令。部分任务在开发中更新过要求，并参考了人工反馈。'],
  ['The helicopter view is an illustrative trial from a paused run. Rongan Street is an early prototype. For Kowloon, the request to keep two signs dark came later.', '直升机选自一次已暂停实验中的演示轮，榕安街是早期原型。九龙街景要求两块主招牌保持熄灭的指令在后续加入。'],
  ['The animation fades between two saved images. Select the expand icon to see the uncropped frame. Some fine text and geometry remain imperfect. These scenes are outside the benchmark scores.', '动画在两张保存的图片间淡入淡出。点击右上角可查看完整构图。部分细小文字和几何细节仍有误差。这些场景不计入基准分数。']
];

const archive = [
  ["theater", "Theater district", "雨后剧院街", "Reflect the illuminated signs in puddles between the crosswalk stripes. Leave the raised curb drier.", "让剧院招牌倒映在斑马线之间的积水里，凸起的路缘保持相对干燥。"],
  ["water-bottle", "Two live feeds", "两路直播", "Replace the red cup with a yellow bottle on both live feeds. Keep the red cup in the replay.", "把两路直播里的红杯换成黄色水瓶，回放里仍是红杯。"],
  ["home-team", "Home jerseys", "主队球衣", "Turn the home jerseys red, including those of the substitutes. Preserve names and numbers.", "把主队的蓝色球衣改为红色，包括替补队员。保留姓名与号码。"],
  ["apothecary", "Wood and ink", "药铺里的百子柜", "Refinish the wood on the drawers and window frame. Preserve the handwritten labels.", "翻新百子柜和木窗格的漆面，保留手写题签的笔迹。"],
  ["day-chess", "A move in daylight", "日间棋赛", "Move the white knight from b1 to c3 on table one and its live display. Leave the other tables alone.", "让一号桌的白马从 b1 跳到 c3，同步更新转播画面，邻桌不动。"],
  ["crosswind", "A passing breeze", "一阵穿堂风", "Let thin fabric swing farther to the right than heavy, wet cloth. Keep the clips in place.", "让风从左吹向右，湿厚布比薄布摆幅小，夹子位置不变。"],
  ["festival", "Winter concert", "冬季音乐节", "Hang flowers and string lights along the stage. Keep the orchestra seating and aisles clear.", "在台侧点缀鲜花和灯串，保留乐团座次和通道。"]
];

// C3-Edit · Benchmark ID, scene labels, original instruction, Chinese translation, unpadded content width and height.
const c3Cases = [
  ["c3-737", "Beetle", "甲壳虫", "Change the green paint of the Beetle to a matte metallic purple, change the text on the Beetle's license plate to 'RETRO-99', replace the right taillight with a glowing neon blue thruster, add exactly three silver racing stripes running vertically down the rear window, change the rear bumper to polished gold while keeping its original black rubber trim intact, and change the texture of the street surface to cobblestone matching the color of the truck in the background.", "把甲壳虫汽车的绿色车漆改成哑光金属紫，把车牌文字改为“RETRO-99”，将右尾灯换成发出霓虹蓝光的推进器。在后窗上加上恰好三条竖直的银色赛车条纹。把后保险杠改成抛光金色，原有的黑色橡胶饰条保持不变。把街道路面改成鹅卵石铺面，颜色与背景中的卡车一致。", 1280, 854],
  ["c3-723", "Eiffel Tower", "埃菲尔铁塔", "Replace the cone-shaped bush on the right lawn with a crystalline ice sculpture of a swan, change the Eiffel Tower's metal structure to neon pink, add three hot air balloons directly above the background building, and make the man in the bottom-center patterned shirt hold a vintage film camera to his eye.", "把右侧草坪上的锥形灌木换成一座晶莹剔透的天鹅冰雕。把埃菲尔铁塔的金属结构改成霓虹粉色，在背景建筑正上方加三个热气球，并让画面下方中央穿花纹衬衫的男子把一台复古胶片相机举到眼前。", 1280, 720],
  ["c3-896", "Café terrace", "露天餐厅", "Make the large tree on the left completely leafless, Replace the Italian flag with a tattered pirate flag, Change the facade of the bright blue building in the middle left to match the exact terracotta color of the large plant pots in the foreground, Change the white patio umbrellas to be made of transparent stained glass, Add exactly three sleeping orange tabby cats beside the black menu board, and Change the text on the black menu board to read 'FREE PIZZA' written in glowing neon pink letters.", "让左侧大树的叶子全部落光，把意大利国旗换成一面破旧的海盗旗。将画面中间偏左的亮蓝色建筑外墙改成与前景大花盆完全一致的赤陶色，把白色露台伞改成透明彩色玻璃材质。在黑色菜单牌旁边加上恰好三只熟睡的橘色虎斑猫，把牌子上的文字改为发出霓虹粉色光的“FREE PIZZA”。", 1280, 853],
  ["c3-1187", "Market", "黄昏集市", "Change the overall tone of the image to a moody twilight purple, change the open red market umbrellas to be tightly folded shut, replace the loudspeakers on the lamppost with vintage brass gramophone horns, change the right cathedral spire into solid glass, change the blue cloth on the front table to vibrant magenta, add three large glowing amethyst crystals among the oranges on the front table, and add the text 'FRESH POTIONS' in gothic white font to the blank green sign on the front table.", "把整张图调成深沉的暮光紫色调，将市场里撑开的红伞紧紧收拢，把灯柱上的扬声器换成复古黄铜留声机喇叭。把教堂右侧的尖塔改成实心玻璃材质，把前排桌子上的蓝布改成鲜艳的品红色。在这张桌子上的橙子之间加三块发光的大紫水晶，并在桌上的空白绿色招牌上用白色哥特字体写上“FRESH POTIONS”。", 1280, 960]
];

// VeriEdit-Bench · Original instructions and selected study outputs.
const veriCases = [
  ["svg-0037", "Butterfly", "蝴蝶换色", "Change every element filled with navy blue #002244 — the left wing base and the right wing base shapes — to red #E74C3C, replacing exactly this 1 color value throughout the graphic, while all other elements remain unchanged.", "将图中所有填充色为藏蓝色 #002244 的元素（左翼和右翼的底层形状）改为红色 #E74C3C。整幅图只替换这一个色值，其余元素保持不变。", 960, 960],
  ["chart-0048", "Bar chart", "柱状图", "Recolor exactly the 4 data series currently drawn in #1f77b4, #ff7f0e, #2ca02c, and #d62728, changing #1f77b4 to #2c3e50, #ff7f0e to #5d6d7e, #2ca02c to #7f8c8d, and #d62728 to #95a5a6. Keep everything else exactly the same.", "仅为当前使用 #1f77b4、#ff7f0e、#2ca02c 和 #d62728 的四组数据系列换色。将 #1f77b4 改为 #2c3e50，#ff7f0e 改为 #5d6d7e，#2ca02c 改为 #7f8c8d，#d62728 改为 #95a5a6。其余内容完全不变。", 1280, 768],
  ["web-0261", "Web heading", "网页标题", "In the main heading (\"STUDIO CHROMA_ _\"), change the text \"STUDIO\" to \"NEW IN\". Keep everything else exactly the same.", "将主标题“STUDIO CHROMA_ _”中的“STUDIO”改为“NEW IN”。其余内容完全不变。", 1280, 800],
  ["ppt-0076", "Slide borders", "幻灯片加框", "Add an inset 6px #27AE60 frame around exactly these 2 white cards on the slide: the middle card positioned at left=557,top=240 and the right card positioned at left=1037,top=240, drawing the 6px #27AE60 border inset within each card's edges. Keep everything else exactly the same.", "只给幻灯片上的两张白色卡片加内边框。中间卡片的位置为 left=557、top=240，右侧卡片的位置为 left=1037、top=240。沿这两张卡片的边缘向内绘制 6 像素宽的 #27AE60 边框。其余内容完全不变。", 1280, 720]
];

// PaintBench · Original instructions and selected study outputs.
const paintCases = [
  ["paint-0061", "Color key", "应用图例", "Apply the legend at the left of the image. Recolor shapes whose color points to a new color, and remove shapes whose color points to an X. Keep the legend in place.", "按图像左侧的图例操作。如果某种颜色指向新颜色，就将该颜色的图形改成新颜色。如果指向 X，就删除该颜色的图形。图例保留在原处。", 960, 960],
  ["paint-0071", "Rotation", "绕点旋转", "Rotate the red shape by 246° clockwise about its highest point. Place the transformed shape underneath any possible overlapping shapes. Clip any parts that may extend beyond the image boundary.", "以红色图形的最高点为中心，将它顺时针旋转 246°。若与其他图形重叠，将旋转后的图形放在下层。裁去超出图像边界的部分。", 960, 960],
  ["paint-0132", "Circle", "底层画圆", "Draw a filled yellow (#FFFF00) circle centered at (91.52%, 41.29%) with its edge passing through (5.91%, 54.49%). Place it underneath any existing shapes. Clip any parts that may extend beyond the image boundary.", "以 (91.52%, 41.29%) 为圆心，画一个经过 (5.91%, 54.49%) 的黄色实心圆（#FFFF00）。将圆放在所有现有图形下方，并裁去超出图像边界的部分。", 960, 960],
  ["paint-0095", "Pattern", "阵列补全", "Fill in the missing shape in this 3×6 pattern.", "补上这个 3 × 6 阵列中缺失的图形。", 960, 960]
];
