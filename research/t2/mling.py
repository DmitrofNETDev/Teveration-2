# Does the model follow prompts in other scripts? CLIP score (against the ENGLISH text) of pictures made from translations.
import sys, os, json, numpy as np, torch
sys.path.insert(0, "D:/Dev/Teveration-1")
from teveration import Teveration
from PIL import Image
P = {
 "en": ["A red fox sitting in the snow.", "A bowl of ramen with a boiled egg.", "A lighthouse on a rocky coast at sunset.", "A cat sleeping on a wooden chair.",
        "A yellow taxi on a rainy city street at night.", "A field of sunflowers under a blue sky.", "An old man reading a newspaper in a cafe.", "A sailboat on a calm lake with mountains."],
 "zh": ["一只坐在雪地里的红狐狸。", "一碗放着煮鸡蛋的拉面。", "日落时岩石海岸上的灯塔。", "一只睡在木椅上的猫。", "夜晚下雨的城市街道上的一辆黄色出租车。", "蓝天下的一片向日葵田。", "一位在咖啡馆里看报纸的老人。", "群山环绕的平静湖面上的一艘帆船。"],
 "ja": ["雪の中に座っている赤いキツネ。", "ゆで卵が入ったラーメン。", "夕暮れの岩の多い海岸の灯台。", "木の椅子で眠っている猫。", "雨の夜の街を走る黄色いタクシー。", "青空の下のひまわり畑。", "カフェで新聞を読んでいる老人。", "山々に囲まれた静かな湖のヨット。"],
 "ko": ["눈 속에 앉아 있는 붉은 여우.", "삶은 달걀이 올라간 라멘 한 그릇.", "해질녘 바위 해안의 등대.", "나무 의자 위에서 자는 고양이.", "비 오는 밤 도시 거리의 노란 택시.", "푸른 하늘 아래 해바라기 밭.", "카페에서 신문을 읽는 노인.", "산으로 둘러싸인 잔잔한 호수 위의 범선."],
 "ru": ["Рыжая лиса сидит на снегу.", "Миска рамена с варёным яйцом.", "Маяк на скалистом берегу на закате.", "Кошка спит на деревянном стуле.", "Жёлтое такси на дождливой ночной улице.", "Поле подсолнухов под голубым небом.", "Пожилой мужчина читает газету в кафе.", "Парусник на спокойном озере в горах."],
 "ar": ["ثعلب أحمر يجلس في الثلج.", "وعاء من الرامن مع بيضة مسلوقة.", "منارة على ساحل صخري عند الغروب.", "قطة نائمة على كرسي خشبي.", "سيارة أجرة صفراء في شارع ممطر ليلاً.", "حقل من عباد الشمس تحت سماء زرقاء.", "رجل عجوز يقرأ صحيفة في مقهى.", "قارب شراعي على بحيرة هادئة بين الجبال."],
}
model = sys.argv[1]
tev = Teveration(model=model, device="auto", quality="balanced")
imgs = {}
for lang, ps in P.items():
    out = []
    for seed in (0, 1):
        out.append(np.asarray(tev.text_to_image(ps, seed=seed)))
    imgs[lang] = np.concatenate(out)
tev.close()
import open_clip
m, _, pre = open_clip.create_model_and_transforms("ViT-L-14-336", force_quick_gelu=True, pretrained="D:/AI/jeveration/models/clip/open_clip_model.safetensors")
m = m.cuda().eval(); tok = open_clip.get_tokenizer("ViT-L-14-336")
with torch.no_grad():
    te = m.encode_text(tok(P["en"] * 2).cuda()).float(); te = te / te.norm(dim=-1, keepdim=True)
    res = {}
    for lang, u8 in imgs.items():
        x = torch.stack([pre(Image.fromarray(a)) for a in u8]).cuda()
        ie = m.encode_image(x).float(); ie = ie / ie.norm(dim=-1, keepdim=True)
        s = (ie * te).sum(-1)
        res[lang] = round(float(s.mean()), 4)
print(json.dumps(res))
grid = np.concatenate([np.concatenate(list(imgs[l][:8]), 1) for l in P], 0)
Image.fromarray(grid).resize((grid.shape[1] // 4, grid.shape[0] // 4)).save(sys.argv[2])
