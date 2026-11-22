"""Rebuild the manuscript from the edited Word file for the revision.

    python manuscript/v2/build_revision_v2.py

Version 2: adds the two human checks (relevance labels and anchored captions) from results/revision.

Keeps the title, authors, styles, every image the authors placed (Figs. 1-5, 8) and Tables II-V from
manuscript.docx; rewrites the text and Tables I, VI-IX from results/revision. Citations are written [@key] and
numbered by first appearance (IEEE).
"""
import copy
import re
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "source" / "edited_v1.docx"
OUT = HERE / "What Recaptioning Forgets - Separating Style from Knowledge Loss in Vision-Language Training Data v2.docx"
RFIG = HERE.parent.parent / "results" / "revision" / "figures"

REFS = {
    "clip": 'A. Radford *et al.*, “Learning transferable visual models from natural language supervision,” in *Proc. 38th Int. Conf. Mach. Learn. (ICML)*, 2021, pp. 8748–8763.',
    "datacomp": 'S. Y. Gadre *et al.*, “DataComp: In search of the next generation of multimodal datasets,” in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, Datasets and Benchmarks Track, 2023.',
    "nguyen": 'T. Nguyen, S. Y. Gadre, G. Ilharco, S. Oh, and L. Schmidt, “Improving multimodal datasets with image captioning,” in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, Datasets and Benchmarks Track, 2023.',
    "laclip": 'L. Fan, D. Krishnan, P. Isola, D. Katabi, and Y. Tian, “Improving CLIP training with language rewrites,” in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2023.',
    "veclip": 'Z. Lai *et al.*, “VeCLIP: Improving CLIP training via visual-enriched captions,” in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2024.',
    "capsfusion": 'Q. Yu *et al.*, “CapsFusion: Rethinking image-text data at scale,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2024.',
    "recap": 'X. Li *et al.*, “What if we recaption billions of web images with LLaMA-3?,” in *Proc. 42nd Int. Conf. Mach. Learn. (ICML)*, vol. 267, 2025, pp. 35957–35976.',
    "kale": 'A. Awadalla *et al.*, “BLIP3-KALE: Knowledge augmented large-scale dense captions,” arXiv:2411.07461, 2024.',
    "revisit": 'Z. Lai *et al.*, “Revisit large-scale image-caption data in pre-training multimodal foundation models,” in *Proc. 13th Int. Conf. Learn. Represent. (ICLR)*, 2025.',
    "udandarao": 'V. Udandarao *et al.*, “No ‘zero-shot’ without exponential data: Pretraining concept frequency determines multimodal model performance,” in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2024.',
    "parashar": 'S. Parashar *et al.*, “The neglected tails in vision-language models,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2024.',
    "shumailov": 'I. Shumailov, Z. Shumaylov, Y. Zhao, N. Papernot, R. Anderson, and Y. Gal, “AI models collapse when trained on recursively generated data,” *Nature*, vol. 631, pp. 755–759, 2024, doi: 10.1038/s41586-024-07566-y.',
    "alemohammad": 'S. Alemohammad *et al.*, “Self-consuming generative models go MAD,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2024.',
    "florence2": 'B. Xiao *et al.*, “Florence-2: Advancing a unified representation for a variety of vision tasks,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2024.',
    "bert": 'J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “BERT: Pre-training of deep bidirectional transformers for language understanding,” in *Proc. Conf. North Amer. Chapter Assoc. Comput. Linguist. (NAACL-HLT)*, 2019, pp. 4171–4186.',
    "altogether": 'H. Xu *et al.*, “Altogether: Image captioning via re-aligning alt-text,” in *Proc. Conf. Empir. Methods Nat. Lang. Process. (EMNLP)*, 2024.',
    "kandpal": 'N. Kandpal, H. Deng, A. Roberts, E. Wallace, and C. Raffel, “Large language models struggle to learn long-tail knowledge,” in *Proc. 40th Int. Conf. Mach. Learn. (ICML)*, 2023.',
    "oven": 'H. Hu *et al.*, “Open-domain visual entity recognition: Towards recognizing millions of Wikipedia entities,” in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2023.',
    "evqa": 'T. Mensink *et al.*, “Encyclopedic VQA: Visual questions about detailed properties of fine-grained categories,” in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2023.',
    "hataya": 'R. Hataya, H. Bao, and H. Arai, “Will large-scale generative models corrupt future datasets?,” in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2023.',
    "tale": 'E. Dohmatob, Y. Feng, P. Yang, F. Charton, and J. Kempe, “A tale of tails: Model collapse as a change of scaling laws,” in *Proc. 41st Int. Conf. Mach. Learn. (ICML)*, 2024.',
    "strong": 'E. Dohmatob, Y. Feng, A. Subramonian, and J. Kempe, “Strong model collapse,” in *Proc. 13th Int. Conf. Learn. Represent. (ICLR)*, 2025.',
    "gerstgrasser": 'M. Gerstgrasser *et al.*, “Is model collapse inevitable? Breaking the curse of recursion by accumulating real and synthetic data,” in *Proc. Conf. Lang. Model. (COLM)*, 2024.',
    "gillman": 'N. Gillman *et al.*, “Self-correcting self-consuming loops for generative model training,” in *Proc. 41st Int. Conf. Mach. Learn. (ICML)*, 2024.',
    "ferbach": 'D. Ferbach, Q. Bertrand, A. J. Bose, and G. Gidel, “Self-consuming generative models with curated data provably optimize human preferences,” in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2024.',
    "hu": 'Z. Hu, M. Rostami, and J. Thomason, “Multi-modal synthetic data training and model collapse: Insights from VLMs and diffusion models,” arXiv:2505.08803, 2025.',
    "tmars": 'P. Maini, S. Goyal, Z. C. Lipton, J. Z. Kolter, and A. Raghunathan, “T-MARS: Improving visual representations by circumventing text feature learning,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2024.',
    "oh": 'G. Oh *et al.*, “A matched-budget audit framework for recaptioned image-text supervision distributions,” arXiv:2610.00952, 2026.',
    "lit": 'X. Zhai *et al.*, “LiT: Zero-shot transfer with locked-image text tuning,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2022.',
    "spacy": 'M. Honnibal, I. Montani, S. Van Landeghem, and A. Boyd, “spaCy: Industrial-strength natural language processing in Python,” Zenodo, 2020, doi: 10.5281/zenodo.1212303.',
    "llava": 'H. Liu, C. Li, Q. Wu, and Y. J. Lee, “Visual instruction tuning,” in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2023.',
    "llama3": 'A. Grattafiori *et al.*, “The Llama 3 herd of models,” arXiv:2407.21783, 2024.',
    "qwen": 'A. Yang *et al.* (Qwen Team), “Qwen2.5 technical report,” arXiv:2412.15115, 2024.',
    "siglip": 'X. Zhai, B. Mustafa, A. Kolesnikov, and L. Beyer, “Sigmoid loss for language image pre-training,” in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2023.',
    "openclip": 'M. Cherti *et al.*, “Reproducible scaling laws for contrastive language-image learning,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2023.',
    "flickr": 'P. Young, A. Lai, M. Hodosh, and J. Hockenmaier, “From image descriptions to visual denotations: New similarity metrics for semantic inference over event descriptions,” *Trans. Assoc. Comput. Linguist.*, vol. 2, pp. 67–78, 2014.',
    "coco": 'T.-Y. Lin *et al.*, “Microsoft COCO: Common objects in context,” in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2014, pp. 740–755.',
}

Y, P, N = "✓", "◐", "✗"
# Table I: every work cited. Columns: S synthetic/rewritten captions, T long-tail or entity concepts,
# M trains or evaluates VL models, G training on generated data, R provides a dataset/benchmark/model/tool.
TABLE1 = [
    ("coco", 2014, N, N, N, N, Y, "Human-written captions; zero-shot retrieval benchmark used here."),
    ("flickr", 2014, N, N, N, N, Y, "Human-written captions; zero-shot retrieval benchmark used here."),
    ("bert", 2019, N, N, N, N, Y, "Text encoder pretrained on text only; our main text encoder."),
    ("spacy", 2020, N, N, N, N, Y, "NLP library; our name and noun extraction."),
    ("clip", 2021, N, N, Y, N, Y, "Contrastive pretraining on web alt-text; source of our image encoder."),
    ("lit", 2022, N, N, Y, N, N, "Frozen image encoder with a trained text encoder; our training setup."),
    ("datacomp", 2023, N, N, Y, N, Y, "Benchmark for curating web image-text data at scale."),
    ("nguyen", 2023, Y, N, Y, N, N, "Synthetic captions help retrieval but are less diverse; mixing with raw text works best."),
    ("laclip", 2023, Y, N, Y, N, N, "LLM rewrites of the original text as augmentation for CLIP."),
    ("kandpal", 2023, N, Y, N, N, N, "LLM factual accuracy tracks how often an entity appears in pretraining."),
    ("hataya", 2023, N, N, Y, Y, N, "Generated images mixed into datasets can harm downstream models."),
    ("llava", 2023, N, N, Y, N, Y, "Visual instruction tuning; architecture of the dataset's recaptioner."),
    ("siglip", 2023, N, N, Y, N, Y, "Image-text pretraining with a sigmoid loss; our second image encoder."),
    ("openclip", 2023, N, N, Y, N, Y, "Open CLIP models and scaling laws; our model library."),
    ("oven", 2023, N, Y, Y, N, Y, "Benchmark that links images to millions of Wikipedia entities."),
    ("evqa", 2023, N, Y, Y, N, Y, "Visual questions about properties of fine-grained categories and instances."),
    ("veclip", 2024, Y, N, Y, N, N, "LLaVA captions merged with alt-text by an LLM for CLIP training."),
    ("capsfusion", 2024, Y, P, Y, N, Y, "LLM fusion of raw and synthetic captions; synthetic-only captions lose world knowledge."),
    ("udandarao", 2024, N, Y, Y, N, Y, "Zero-shot accuracy grows log-linearly with concept frequency; Let-It-Wag benchmark."),
    ("parashar", 2024, N, Y, Y, N, N, "CLIP is weakest on its rarest pretraining concepts."),
    ("shumailov", 2024, N, Y, N, Y, N, "Recursive training on generated data removes the tails of the distribution."),
    ("alemohammad", 2024, N, P, N, Y, N, "Self-consuming image generators degrade without fresh real data."),
    ("florence2", 2024, N, N, Y, N, Y, "Compact vision-language model; our second recaptioner."),
    ("altogether", 2024, Y, P, Y, N, N, "Re-aligns alt-text to the image so that captions keep its details."),
    ("kale", 2024, Y, P, Y, N, Y, "Alt-text knowledge added to synthetic dense captions; 218M-pair dataset."),
    ("tale", 2024, N, Y, N, Y, N, "Truncated tails change scaling laws under model collapse."),
    ("gerstgrasser", 2024, N, N, N, Y, N, "Accumulating real and synthetic data avoids collapse."),
    ("gillman", 2024, N, N, N, Y, N, "Self-correction keeps self-consuming loops stable."),
    ("ferbach", 2024, N, N, N, Y, N, "Curated self-consuming loops optimise human preferences."),
    ("tmars", 2024, N, N, Y, N, N, "Filtering pairs with text in the image changes what CLIP learns."),
    ("llama3", 2024, N, N, N, N, Y, "Language model behind the dataset's recaptioner."),
    ("qwen", 2024, N, N, N, N, Y, "Language model; our LLM-fusion baseline."),
    ("recap", 2025, Y, N, Y, N, Y, "1.3B images recaptioned with a LLaMA-3-based LLaVA; mixing helps CLIP; source of our data."),
    ("revisit", 2025, Y, N, Y, N, N, "Synthetic captions alone can hurt CLIP; keeping alt-text as well works better across model types."),
    ("strong", 2025, N, N, N, Y, N, "Even a small share of synthetic data can cause collapse."),
    ("hu", 2025, P, N, Y, Y, N, "Model collapse in multimodal loops of vision-language and diffusion models."),
    ("oh", 2026, Y, N, N, N, Y, "Audits recaptioned corpora for text-to-image training at a fixed caption-length budget."),
    (None, 2026, Y, Y, Y, P, N, "This work: name loss under a style-free test in three setups; fixes compared at a matched budget."),
]

# ----------------------------------------------------------------------------------------------- the text
B = []  # blocks
h2 = lambda t: B.append(("h2", t))
h3 = lambda t: B.append(("h3", t))
p = lambda t: B.append(("p", t))
li = lambda t: B.append(("li", t))
img = lambda k: B.append(("img", k))
newimg = lambda path, w: B.append(("newimg", path, w))
cap = lambda t: B.append(("cap", t))
ttl = lambda n, t: B.append(("ttl", n, t))
reuse = lambda k: B.append(("reuse", k))
table = lambda head, rows, widths, size=8: B.append(("table", head, rows, widths, size))

h2("Abstract")
p("Large vision-language datasets are now often recaptioned: a captioning model replaces each image's web alt-text "
  "with a fluent synthetic description. Synthetic captions tend to drop specific content, such as place names and "
  "brands. The usual way to measure the effect queries trained models with the original alt-text, which also "
  "rewards a model for matching the alt-text writing style. We separate the two effects. On 100,000 image-text "
  "pairs from Recap-DataComp-1B, we train text encoders against frozen CLIP and SigLIP image encoders under twelve "
  "caption strategies, using the dataset's LLaMA-3-based recaptions and a fine-tuned Florence-2 captioner, in 170 "
  "training runs. Each model is scored with retrieval queries in three caption styles and with style-free queries "
  "that contain only a concept name. The recaptions keep 6.6% of alt-text names by automatic count and 18.8% by "
  "hand check. With alt-text queries, models trained on synthetic captions lose 28–39% of retrieval accuracy, yet "
  "each query style favours the model trained in that style. On style-free queries a smaller but real loss "
  "remains: synthetic captions lower the AUC for hand-checked names in all three model setups, by 0.017 to 0.048 "
  "where three seeds are available, while Florence-2 captions keep common nouns. A blind check by two "
  "annotators shows that, with Florence-2 captions, this loss lies in names linked to an image by context; names "
  "visible in the image are kept, while LLaMA-3 captions lose some of those too. With our Florence-2 captioner, "
  "anchoring, which makes the captioner mention an image's names, recovers about 70% of the name gap with 0.3 "
  "original words per image, far more than random retention of alt-text at the same word budget, and annotators "
  "found that it contradicted the image in only 1 of 100 captions. "
  "Targeted selection shows no detectable benefit beyond anchoring, and LLM fusion recovers almost none of the gap. The study offers a style-controlled test for recaptioned data "
  "and a cheap way to keep names in it.")
p("**Index Terms**: vision-language models, synthetic captions, recaptioning, contrastive learning, long-tail "
  "concepts, dataset curation, evaluation.")

h2("I. Introduction")
p("Contrastive vision-language models such as CLIP learn to match images and text from large collections of web "
  "image-text pairs [@clip], [@datacomp]. The text in these pairs is usually the alt-text that came with each image "
  "on the web. Alt-text is short and noisy. It is often unrelated to the image, and it is written for search "
  "engines and screen readers rather than for model training. A popular fix is recaptioning, in which a captioning "
  "model writes a new description for every image [@nguyen], [@laclip], [@veclip], [@capsfusion], [@recap]. "
  "Recap-DataComp-1B, for example, recaptioned 1.3 billion web images with a LLaMA-3-based captioner [@recap]. "
  "Models trained on such captions score higher on standard retrieval and classification benchmarks, although "
  "recent work finds that synthetic captions work best alongside the original text rather than in its place "
  "[@nguyen], [@revisit].")
p("There is a catch. A captioner describes what it can see, in general words. Alt-text often carries what it "
  "cannot see: the name of a place, the brand of a product, the title of a book or the model number of a camera. "
  "These specific concepts sit in the long tail of the data, where vision-language models are already weak "
  "[@udandarao], [@parashar]. Yu et al. noted that synthetic captions lack this kind of world knowledge "
  "[@capsfusion]. Work on training with generated data also warns that rare content is the first to go "
  "[@shumailov], [@alemohammad]. If recaptioning removes names from the training text, models trained on it may "
  "not learn them.")
p("Measuring this loss is harder than it looks. The usual test queries a trained model with the original alt-text "
  "of held-out images, or with human captions. A model trained on synthetic captions then faces a change of "
  "writing style as well as any gap in knowledge, and a drop in retrieval accuracy cannot tell the two apart. The "
  "same problem affects the proposed fixes. LLM fusion of alt-text and synthetic captions [@veclip], "
  "[@capsfusion] and mixing the two [@nguyen], [@recap] are usually judged on benchmarks alone, and seldom against "
  "the simple baseline of keeping the same amount of original text at random.")
p("This paper runs a controlled study of what recaptioning removes and what a model loses as a result. We take "
  "100,000 training pairs from Recap-DataComp-1B and compare two recaptioners: the dataset's own LLaMA-3-based "
  "captions [@recap] and a Florence-2 captioner that we fine-tune on the same images [@florence2]. We train a text "
  "encoder against a frozen image encoder under twelve caption strategies, in three setups: BERT [@bert] with a "
  "CLIP image encoder, CLIP's own pretrained text encoder, and BERT with a SigLIP image encoder. The strategies "
  "range from alt-text only, through random and targeted retention of original captions and name anchoring, to "
  "LLM fusion. We score every model with queries in three caption styles and with style-free queries that "
  "contain only a concept name, and we give concept-level confidence intervals for the style-free results.")
p("The main contributions are as follows.")
li("We measure concept loss at the caption level on real recaptions, with an automatic count, a hand check and a "
   "breakdown by concept frequency.")
li("We show that the standard alt-text query test is confounded by caption style, and we give a style-free test "
   "based on name-only queries, hand-checked names and per-concept AUC.")
li("With this test, we show that synthetic captions cost name knowledge in all three model setups. With "
   "Florence-2 captions the loss falls on names and common nouns are kept; with LLaMA-3 captions and a BERT "
   "encoder, common nouns drop as much as names. A blind human check of the relevance labels shows that, with "
   "Florence-2 captions, the loss lies in names linked to an image by context rather than names visible in it; "
   "with LLaMA-3 captions, visible names are affected too.")
li("We compare fixes on the style-free test at a matched budget of original words. With our Florence-2 "
   "captioner, name anchoring recovers most of the name gap with a fraction of the word budget that random "
   "retention needs, and annotators found that anchored captions rarely contradict the image. Targeted selection "
   "shows no detectable benefit beyond anchoring, and LLM fusion recovers almost none of the gap. The standard test ranks anchoring below random "
   "retention, which shows how the style confound can mislead.")
li("We test whether concept loss compounds when a captioner is retrained on its own captions, and find no change "
   "over three generations.")
p("Section II reviews related work. Section III describes the data, the recaptioners, the strategies and the "
  "evaluation. Section IV reports and discusses the results, and Section V concludes the paper.")

h2("II. Literature Review")
h3("A. Recaptioning for Vision-Language Training")
p("Nguyen et al. replaced the raw text of DataComp pairs with captions from BLIP-2 and other captioning models and "
  "trained CLIP models on the result [@nguyen]. Synthetic captions improved retrieval, but they were less diverse "
  "than the raw text, and a mix of the two worked best. LaCLIP rewrote each caption with a large language model, "
  "so the rewrite keeps the content of the original text [@laclip]. VeCLIP generated visual captions with LLaVA "
  "and then used an LLM to merge them with the alt-text [@veclip]. CapsFusion also fused raw and synthetic "
  "captions with an LLM, after showing that models trained only on synthetic captions lose world knowledge and "
  "scale poorly [@capsfusion]. Recap-DataComp-1B recaptioned 1.3 billion images with a LLaVA model built on "
  "LLaMA-3 and found that a mix of original and new captions gave the best CLIP models [@recap]. Lai et al. "
  "compared short and dense synthetic captions with alt-text across CLIP, multimodal LLMs and diffusion models, "
  "and found that keeping both beats synthetic captions alone [@revisit]. Altogether edits the existing alt-text "
  "to fit the image, since captions written from scratch tend to drop or generalise the specific details that "
  "alt-text holds [@altogether]. BLIP3-KALE works at a larger scale, adding knowledge from the alt-text to "
  "synthetic dense captions to build 218 million factually grounded captions [@kale]. Together, these studies show that synthetic captions lose detail and that "
  "original text helps. Most of them judge the effect on downstream benchmarks, however, and do not test which concepts "
  "a trained model loses once caption style is held fixed.")
h3("B. Long-Tail and Entity Concepts")
p("A model's accuracy on a concept depends on how often the concept appears in its training data. Udandarao et "
  "al. showed that zero-shot performance of CLIP-style models grows only log-linearly with concept frequency, and "
  "they released the Let-It-Wag benchmark of long-tail concepts [@udandarao]. Parashar et al. found that CLIP is "
  "weakest on the rarest concepts in its pretraining data [@parashar]. Large language models show the same "
  "pattern for factual knowledge about rare entities [@kandpal]. Entity benchmarks make the point directly: OVEN "
  "asks models to link images to Wikipedia entities [@oven], and Encyclopedic-VQA asks about properties of "
  "specific instances [@evqa], and current models do poorly on both. Names and rare nouns are exactly the content "
  "that alt-text carries and a captioner is likely to omit, so recaptioning may push these concepts further into "
  "the tail.")
h3("C. Training on Generated Data")
p("Shumailov et al. showed that models trained recursively on their own output lose the tails of the original "
  "distribution, first the rare events and then the variance [@shumailov]. Alemohammad et al. found a similar "
  "decline in image generators trained in self-consuming loops without enough fresh real data [@alemohammad]. "
  "Hataya et al. showed that generated images mixed into a training set can harm downstream models [@hataya]. "
  "Dohmatob et al. linked collapse to scaling laws, showing that truncated tails change how error falls with data "
  "[@tale], and later showed that even a small share of synthetic data can cause collapse in some settings "
  "[@strong]. Other work is more hopeful. Accumulating real and synthetic data, instead of replacing one with the "
  "other, avoids collapse in several settings [@gerstgrasser]. Self-correction [@gillman] and curation "
  "[@ferbach] can also keep a loop stable. Hu et al. extended the question to multimodal loops of vision-language "
  "and diffusion models [@hu]. Most of this work studies generators trained on their own samples. Recaptioning "
  "is a different case: the images stay real, and only the text is replaced. We use this literature as "
  "motivation only. Our generational test (Section III-H) concerns a captioner, not a self-consuming generator.")
h3("D. Measuring the Effect of Training Data")
p("Data curation choices change what a model learns. T-MARS, for instance, showed that filtering pairs whose "
  "images contain the caption text changes downstream accuracy [@tmars]. Oh et al. audit recaptioned corpora for "
  "text-to-image training at a fixed caption-length budget, scoring coverage, faithfulness and caption-surface "
  "quality [@oh]. Their budget is caption length, while ours counts the original alt-text words that reach "
  "training. Our training setup follows locked-image tuning, in which a pretrained image encoder is frozen and "
  "only the text side is trained [@lit]. Table I lists every work cited in this paper, with the questions each "
  "one addresses and its role in this study.")
B.append(("table1",))
h3("E. How This Work Relates to Prior Work")
p("The closest works are the recaptioning studies [@nguyen], [@recap], [@revisit], [@capsfusion], "
  "[@altogether], [@kale]. They report that synthetic captions lose detail and that keeping or reusing the "
  "original text helps, and our caption-level results agree with them. This paper builds on that work in three "
  "ways. It separates caption style from knowledge with a style-free test, so that a drop in accuracy can be read "
  "as lost knowledge. It shows at the model level which kinds of concepts are lost, and in which model setups. "
  "And it compares fixes on that test against random retention at a matched budget of original words. Anchoring, "
  "one of the fixes we test, is close in spirit to Altogether and KALE, which also carry alt-text facts into "
  "synthetic captions [@altogether], [@kale]. We use it as a controlled way to test whether names in captions "
  "reach the model, not as a new captioning method. Oh et al. also compare recaptioned data at a fixed "
  "budget [@oh], but for text-to-image training and with caption length as the budget. Long-tail studies "
  "[@udandarao], [@parashar] relate accuracy to concept frequency in fixed, pretrained models, whereas we change "
  "the captions and measure the effect. Our generational test is narrower than the model-collapse studies "
  "[@shumailov], [@alemohammad], [@tale]: it follows a captioner retrained on its own captions, not a generator "
  "trained on its own samples.")

h2("III. Methodology")
h3("A. Overview")
p("The study has four experiments and a style check. Experiment 1 measures how much of the alt-text content a real "
  "recaptioner keeps. Experiment 2 trains models on the dataset's LLaMA-3-based captions. Experiment 3 trains "
  "models on our own Florence-2 captions and compares preservation strategies. Experiment 4 retrains a captioner "
  "on its own output for several generations. The style check scores the trained models with queries in three "
  "caption styles and with style-free queries, for every strategy and all three model setups. Fig. 1 shows the "
  "full pipeline and Fig. 2 shows the evaluation design.")
img("fig1")
cap("Fig. 1. Pipeline of the study. Images and alt-text come from Recap-DataComp-1B. Three caption sources feed "
    "twelve caption strategies; a text encoder is trained against a frozen image encoder on each, then evaluated. "
    "The dashed path is the generational test.")
h3("B. Data")
p("All pairs come from Recap-DataComp-1B [@recap], in which every web image has its original alt-text and a "
  "LLaMA-3-based recaption. We requested 180,000 image URLs from two files of the dataset, kept pairs whose "
  "alt-text has 4 to 60 words, and downloaded 121,094 images at 512 pixels. Of these, 100,000 form the training "
  "set and 10,000 form the held-out test set. Experiment 1 uses a third file whose images are not part of either "
  "set, giving 203,348 caption pairs.")
p("To check for leakage between the splits, we compared the CLIP image embedding of every test image with those "
  "of all training images. For 177 test images (1.8%), the closest training image has a cosine similarity of at "
  "least 0.95. We keep them in the main results; removing them changes no style-free gap by more than 0.002 AUC.")
h3("C. Concepts")
p("We extract concepts from the alt-text with spaCy [@spacy]. A name is a named entity of type place, location, "
  "facility, organisation, work of art, product or event. Person names are excluded by design. Nouns form a "
  "second concept type. A concept counts as real if it appears on at least two different web domains, which "
  "removes most site-specific noise. The rarest 10% of real nouns, by training-set frequency, are labelled rare "
  "nouns. Caption-level retention is the share of an alt-text's concepts that also appear in the caption written "
  "for the same image.")
p("Automatic detection is imperfect, so we checked two samples by hand. For caption-level retention, we checked "
  "100 random pairs. For the style-free test (Section III-G), we checked the 75 detected names that have at least "
  "five test images, using three example alt-texts for each. Of these, 53 are real names of places, "
  "organisations or brands; 19 are common words or phrases tagged as names, such as “stock photo”, “navy” and "
  "“sale”; and 3 are ambiguous, such as “apple”. The style-free results use the 53 real names, and results on all "
  "75 serve as a robustness check. In both checks, one author reviewed and confirmed every judgement.")
h3("D. Recaptioners")
p("The first recaptioner is the one used to build Recap-DataComp-1B: a LLaVA model [@llava] built on LLaMA-3-8B "
  "[@llama3]. We use its captions as released. The second is Florence-2-base [@florence2], which we recaption with "
  "ourselves. We first fine-tune it for one epoch on the training images, with its vision encoder frozen and a "
  "learning rate of 2 × 10⁻⁶. In this fine-tune, 30% of targets are the alt-text and 70% are the base model's own "
  "detailed captions. We set this share in a pilot study: a captioner fine-tuned on alt-text alone kept 26% of "
  "names, far more than the 7% kept by the real recaptioner. The fine-tuned model then writes one caption per "
  "image with greedy decoding. It keeps about twice as many names as the LLaMA-3 captions (Section IV-A), so it "
  "serves as a controlled, gentler recaptioner rather than a typical production one.")
p("For anchoring, the Florence-2 captioner writes a second caption for each image whose alt-text contains names or "
  "rare nouns. Decoding starts from a prefix that lists up to four of these concepts, so the caption must mention "
  "them. Of the 100,000 training images, 20,636 have such anchors. The anchored names come from the alt-text, so "
  "they are exactly as reliable as the alt-text that the R0 model trains on: anchoring can repeat a wrong name, "
  "but it adds no name that the original text did not contain.")
h3("E. Caption Strategies")
p("Each strategy turns the alt-text and the synthetic captions into exactly one training caption per image. Table "
  "II lists them. We also count the original words per image: the average number of alt-text words that reach "
  "training under a strategy. This is the budget used for matched comparisons. For retention strategies it is the "
  "alt-text kept verbatim. For anchoring and names appended it counts the alt-text words inserted into the "
  "caption, and for LLM fusion the alt-text words that the LLM carried into its output. The fusion budget "
  "therefore depends on the captions it starts from: 2.96 words per image with Florence-2 and 1.88 with LLaMA-3.")
ttl("TABLE II", "Caption Strategies")
reuse("T1")
p("R8, R10 and R11 need anchored captions and run on Florence-2 only. TAS = targeted alt-text selection. IDs follow the study plan; "
  "R6, R7 and R9 were not part of the main study.")
p("Targeted alt-text selection (TAS) chooses which 5% of images keep their alt-text. A concept is eligible if it "
  "is real, appears at least m̂ times in the alt-text, and appears fewer than m̂ times in the synthetic captions. "
  "In other words, it is learnable from the original data but lost after recaptioning. We set m̂ = 4, the "
  "smallest frequency at which the encoder learned a concept in the pilot. Images are ranked by the rarity of "
  "their rarest eligible concept, and each concept may claim at most 3m̂ images. Any budget left after this is "
  "filled at random. R11 uses the same budget with purely random selection, so the pair R10 and R11 isolates the "
  "value of targeting.")
p("For LLM fusion (R13), Qwen2.5-1.5B-Instruct [@qwen] receives both captions and is asked to write one or two "
  "sentences that describe what is visible and keep the specific facts of the web description, such as names, "
  "brands, titles and dates, without adding anything new. This follows the fusion approach of VeCLIP and "
  "CapsFusion [@veclip], [@capsfusion]. We use one small fuser and one prompt; the larger, tuned fusers of those "
  "works may do better.")
h3("F. Model and Training")
p("We follow the locked-image setup [@lit]. The image encoder is frozen, and its embeddings of all images are "
  "computed once. Only the text encoder is trained, so any difference between runs comes from the captions. The "
  "primary setup pairs the CLIP ViT-B/32 image encoder [@clip] with a BERT-base text encoder [@bert] and a linear "
  "projection. BERT has seen text but never images, so it must learn every visual concept from the captions. Two "
  "further setups test how general the results are. One replaces BERT with CLIP's own pretrained text encoder, "
  "fine-tuned from its released weights. The other replaces the image encoder with SigLIP ViT-B/16 [@siglip], "
  "trained with its sigmoid loss. Models are loaded with OpenCLIP [@openclip]. Both image encoders were pretrained "
  "on web alt-text and already separate many named things. Our setup therefore measures how well a text encoder "
  "learns to reach that knowledge from the captions it is given, not how much a jointly trained model would lose.")
p("Every run uses 650 steps at a batch size of 512, about 3.3 passes over the training set. We use AdamW with a "
  "weight decay of 0.1, 100 warm-up steps followed by cosine decay, gradient clipping at 1.0 and mixed precision. "
  "The learning rate is 3 × 10⁻⁴ for BERT and 1 × 10⁻⁵ for the pretrained text encoder. The CLIP setups use the "
  "symmetric contrastive loss with a learnable temperature, and the SigLIP setup uses the sigmoid loss. Captions "
  "are truncated to 77 tokens, which cuts some of the longer LLaMA-3 captions. The seed sets the order of training "
  "batches and the initial weights of new layers. Each configuration runs with three seeds. The one exception is "
  "SigLIP with LLaMA-3 captions in the style check, where R1 and R4 have one seed and R13 was not run. In all, the "
  "study has 170 training runs on two NVIDIA T4 GPUs.")
h3("G. Evaluation")
img("fig2")
cap("Fig. 2. Evaluation design. The same test images are queried in three caption styles, which measures style and "
    "knowledge together, and with style-free name-only queries, which measure knowledge alone.")
p("*1) Retrieval by query style.* Each of the 10,000 test images is queried with a caption of itself, and we "
  "report text-to-image recall at 5 (R@5). We write the queries in three styles: the image's original alt-text, "
  "its LLaMA-3 recaption from the dataset, and our Florence-2 caption of it. Florence-style queries exist for 2,000 "
  "test images. A model trained in one style is expected to do well on queries in that style, whatever it knows. "
  "We also split the alt-text queries into slices: queries with a name (1,490), with a rare noun (308) and with "
  "only common concepts (8,271).")
p("*2) Style-free name-only queries.* To remove caption style, each query contains only a concept, in the "
  "template “a photo of {concept}.” We use every concept with at least five test images: the 53 hand-checked "
  "names and 730 common nouns. No rare noun reaches this threshold. A test image counts as relevant if its "
  "alt-text mentions the concept. Many images show a concept without naming it, so plain recall is unreliable "
  "here. We therefore use a per-concept AUC: for each relevant image, the share of non-relevant images scored "
  "below it, averaged over relevant images and then over concepts. A score of 0.5 is chance. AUC is less affected "
  "than recall by such unlabelled positives, but it does not remove them, and because the labels come from "
  "alt-text they may favour the alt-text model. We test this with human labels in Section IV-F.")
p("*3) Recovery and matched budget.* For a strategy with score s, recovery is (s − R1) / (R0 − R1), the share of "
  "the gap between the synthetic-only and alt-text models that the strategy closes. The random-retention runs "
  "(R1, R3–R5b and R0) give a curve of recovery against original words per image. The matched-budget advantage "
  "of a strategy is its recovery minus the random curve's value at the same budget, by linear interpolation in "
  "words, in percentage points of the gap. A positive value means the strategy beats random retention of the same "
  "amount of alt-text. Interpolating in log(1 + words) instead changes no advantage by more than 3 points.")
p("*4) Uncertainty.* For style-free results, we first average each concept's AUC over seeds, then resample "
  "concepts 2,000 times, pairing the models compared, and report 2.5–97.5 percentile intervals. To test whether "
  "TAS and its random control give the same result, we use two one-sided tests with an equivalence margin of "
  "±0.01 AUC, a little over a quarter of the Florence-2 name gap. For alt-text queries, paired differences "
  "between strategies are tested with a bootstrap over 312 concepts, with a Holm correction within each seed.")
p("*5) Benchmarks.* We report zero-shot text-to-image R@5 on Flickr30k [@flickr] (1,000 images) and MS-COCO "
  "[@coco] (5,000 images), and top-1 accuracy on Let-It-Wag [@udandarao], a classification benchmark of long-tail "
  "concepts.")
p("*6) Human checks.* Two of the authors, working independently, made two further checks. For the relevance "
  "check we took 20 of the 53 names: the nine brands, the NFL and ten places drawn at random, leaving out the "
  "three names that only label an image's source. For each name, the annotators saw every test image whose "
  "alt-text mentions it and the 15 other test images that the models score highest for it, 473 images in all, "
  "and judged whether the image shows the named thing. They saw neither the alt-text nor which group an image "
  "came from. We then recomputed the name AUC of the saved CLIP + BERT text encoders (seeds 0 and 1) on these "
  "labels. Under a strict rule an image is relevant if both annotators say it shows the name, and images with a "
  "disagreement or an “unsure” answer are left out. Under a lenient rule one annotator's “yes” is enough. Test "
  "images that nobody annotated count as not relevant. For the anchoring check, the annotators saw 100 random "
  "training images whose alt-text has a name, each with its alt-text, anchored names and anchored caption. They "
  "judged whether the image fits the name, whether the caption is otherwise right and whether the name is "
  "attached to the wrong thing. We report Cohen's kappa for agreement.")
h3("H. Generational Test")
p("Experiment 4 asks whether concept loss compounds when a captioner learns from its own captions. On 20,000 "
  "training images, the Generation-0 Florence-2 captioner writes captions; a copy is then fine-tuned on those "
  "captions and recaptions the images, and this repeats for three generations. We run the loop with two learning "
  "rates, 2 × 10⁻⁶ and a ten times stronger 2 × 10⁻⁵, and track name and rare-noun retention, vocabulary size, "
  "caption length and distinct-2, the share of distinct word pairs. Captions are decoded greedily, and only the "
  "captioner is tested: we do not train downstream models on later generations.")

h2("IV. Results and Discussion")
h3("A. What Recaptioning Removes")
p("Table III compares the content of the alt-text with that of the synthetic captions. By automatic count, "
  "LLaMA-3 recaptions keep 6.6% of the names in the alt-text (n = 75,198 pairs with a name) and 2.7% of rare nouns "
  "(n = 14,964). The recaptions are five times longer than the alt-text, at 49.5 against 9.8 words, but far more "
  "repetitive: only 8% of their word pairs are distinct, against 66% for the alt-text.")
p("The automatic count is a lower bound. In the hand-checked sample of 100 pairs, 30% of the items flagged as "
  "names were not names, and the detector missed 41% of the real names, mostly brands. Over all 80 real names in "
  "the sample, the recaption kept 15, or 18.8% (95% Wilson interval 12–29%). On the same rows the automatic count "
  "gives 4.5%. Either way, most names are lost. The sample also contains clear brand hallucinations, such as a "
  "Hikvision camera captioned as “DREAMBOX” and a Karbonn phone captioned as “Nokia”.")
p("Loss depends on frequency (Fig. 3). Only 2.5% of nouns seen once in the alt-text survive in the recaption, "
  "against 36% of nouns seen about 500 times. The captioner keeps what is common and drops what is rare, in a "
  "single round of recaptioning.")
p("Our fine-tuned Florence-2 captioner keeps 14.3% of names and 7.6% of rare nouns, about twice as many as LLaMA-3 "
  "by automatic count; we tuned it to do so (Section III-D). Anchored captions keep 98.7% of names and 67.4% of "
  "rare nouns, which shows that the captioner can name a concept when it is told to.")
img("figA1")
cap("Fig. 3. Share of alt-text concepts kept by LLaMA-3 recaptions, by how often the concept appears in the "
    "alt-text.")
ttl("TABLE III", "Caption-Level Retention of Alt-Text Concepts")
reuse("T2")
p("Distinct-2 is the share of distinct word pairs; it depends on corpus size, so it is only given for the two sets "
  "of equal size.")
h3("B. Does the Loss Compound Over Generations?")
p("Table IV follows the Florence-2 captioner over three generations of self-training. Name retention in plain "
  "captions stays at about 14% and rare-noun retention at 7–8.5%, with both learning rates. A ten times stronger "
  "fine-tune changes nothing. The fine-tuning loss explains why. On the alt-text mix the captioner's loss is about "
  "1.8. On its own previous captions it starts at about 0.2, because the model already produces that text. Each "
  "new generation therefore copies the one before.")
p("Anchored captions do narrow slowly. Their mean length falls from 8.0 to 7.0 words with the strong fine-tune, "
  "and their vocabulary shrinks by 12–14% over three generations, while name retention stays at 98.8%. The result "
  "has clear limits. With greedy decoding and a loss near 0.2, the captioner is close to a fixed point almost by "
  "construction, and we test only the captioner, not models trained on later generations. Within these limits, "
  "the main loss happens in the first round of recaptioning.")
img("figA4")
img("figA5")
cap("Fig. 4. Three generations of self-training. (a) Name and rare-noun retention. (b) Vocabulary size and mean "
    "caption length.")
ttl("TABLE IV", "Concept Retention Over Three Generations of Self-Training (Florence-2, 20,000 Images)")
reuse("T3")
p("Retention is measured on the 3,539 images whose alt-text contains a name (769 with a rare noun).")
h3("C. Downstream Cost Measured With Alt-Text Queries")
p("The standard test queries the test images with their own alt-text. On this test, training on synthetic "
  "captions looks costly. With Florence-2 captions, R@5 falls from 0.448 to 0.321, a relative loss of 28%; on name "
  "queries it falls from 0.508 to 0.361 (Table V). With LLaMA-3 captions the fall is larger: 39% with the BERT text "
  "encoder and 27% with the SigLIP image encoder (Table VI).")
p("Two results on this test are hard to explain as a loss of knowledge. First, the drop is almost the same for "
  "every kind of query. With LLaMA-3 captions and the BERT encoder, name queries lose 37% of their R@5 and "
  "common-object queries 39% (Table VI). If the synthetic captions had removed names, name queries should suffer "
  "more. Second, the pretrained CLIP text encoder, which already knows most concepts, loses only 10%. Both results "
  "fit a different explanation: a model trained on synthetic captions is being tested in a writing style it has "
  "never seen.")
p("On this test, random retention of 5% of the alt-text recovers 47% of the gap with Florence-2 and 55–66% with "
  "LLaMA-3. With Florence-2 captions, LLM fusion falls 32 points below random retention at its own budget and "
  "appended names 24 points below (Table V). With LLaMA-3 captions, fusion falls 32 points below with the BERT "
  "encoder and 54 points below with the pretrained text encoder, and appended names 19 and 30 points below "
  "(Table VI). Section IV-G tests whether these "
  "rankings survive once style is removed.")
ttl("TABLE V", "Florence-2 Captions: Strategies Scored With Alt-Text Queries (CLIP + BERT)")
reuse("T4")
p("Means over 3 seeds; seed standard deviations are at most 0.015. Adv. = matched-budget advantage over random "
  "retention, in percentage points of the R1–R0 gap, with alt-text queries. Random-retention rows define the curve "
  "and have no advantage. Table X gives the style-free comparison.")
ttl("TABLE VI", "LLaMA-3 Captions Across Three Model Setups (Alt-Text Queries, R@5)")
table(["Setup", "R0", "R1", "Loss, all (%)", "Loss, names (%)", "Loss, common (%)", "R4: R@5 (rec.)",
       "R13: R@5 (rec.)", "R13 adv. (pts)", "R12 adv. (pts)", "Flickr R@5, R1 / R0"],
      [["CLIP + BERT", "0.448", "0.275", "39", "37", "39", "0.374 (57%)", "0.348 (42%)", "−32.3", "−18.5", "0.630 / 0.514"],
       ["CLIP + pretrained text", "0.836", "0.754", "10", "9", "10", "0.808 (66%)", "0.774 (25%)", "−53.8", "−30.1", "0.861 / 0.855"],
       ["SigLIP + BERT", "0.488", "0.356", "27", "29", "27", "0.428 (55%)", "0.400 (33%)", "–", "–", "0.649 / 0.516"]],
      [1150, 700, 700, 820, 820, 820, 920, 920, 650, 650, 1210])
p("Means over 3 seeds. Loss = (R0 − R1) / R0 on all, name and common-object queries. R4 keeps 0.54 original words "
  "per image and R13 keeps 1.88. Adv. = matched-budget advantage over random retention with alt-text queries, in "
  "points of the gap; SigLIP was run without a random-retention curve.")
h3("D. Style or Knowledge?")
p("Table VII scores the same models with queries in three styles. For each query style, the model trained in that "
  "style wins. On LLaMA-style queries, the LLaMA-trained model reaches 0.822 R@5, against 0.482 for the alt-text "
  "model. On Florence-style queries, the Florence-trained model reaches 0.661, against 0.410. The same pattern "
  "holds in the other two setups: with the pretrained text encoder, LLaMA-style queries give 0.954 for the "
  "LLaMA-trained model against 0.855 for the alt-text model, and with SigLIP, 0.824 against 0.463. The ranking "
  "under alt-text queries is reversed as soon as the queries change style (Fig. 5). Most of the 28–39% gap in "
  "Section IV-C is therefore a style match, not lost knowledge, and retrieval with full captions cannot by itself "
  "show what a model knows.")
newimg(RFIG / "figR3_retrieval_by_query_style.png", 6.5)
cap("Fig. 5. Text-to-image R@5 by query style (CLIP + BERT). For each style, the model trained in that style "
    "retrieves best. Bars are means over three seeds; dots are the seeds.")
ttl("TABLE VII", "Text-to-Image R@5 by Query Style (CLIP + BERT)")
table(["Trained on", "Alt-text queries", "Florence-style queries", "LLaMA-style queries"],
      [["Alt-text (R0)", "**0.449**", "0.410", "0.482"],
       ["Florence-2 only (R1)", "0.322", "**0.661**", "0.565"],
       ["LLaMA-3 only (R1)", "0.276", "0.532", "**0.822**"]],
      [3060, 2100, 2100, 2100], 9)
p("Means over 3 seeds. Florence-style queries cover the 2,000 test images that have a Florence-2 caption. Bold "
  "marks the best model for each query style.")
h3("E. Knowledge Loss on Style-Free Queries")
p("Table VIII and Fig. 6 give the style-free results for every setup. In the primary setup with Florence-2 "
  "captions, name AUC falls from 0.873 to 0.836, a drop of 0.036 (95% CI 0.016 to 0.059), while common nouns "
  "change by only 0.004, an interval that includes zero. Relative to chance, the model loses 10% of its ability to "
  "pick out images of a named thing. With LLaMA-3 captions, names fall by 0.048, but common nouns fall by the "
  "same amount, so in this setup the loss is not selective. Part of the common-noun drop may be a length effect: "
  "LLaMA-3 captions average 50 words, some are cut at the 77-token limit, and the queries are four words long.")
p("The loss persists in the other two setups, though it is smaller with a pretrained text encoder. With CLIP's "
  "pretrained text encoder, names fall by 0.030 with Florence-2 captions and by 0.017 with LLaMA-3 captions, while "
  "common nouns change by less than 0.01 in both cases. With the SigLIP image encoder and Florence-2 captions, "
  "names fall by 0.026 and common nouns by 0.002. The single-seed SigLIP run with LLaMA-3 captions shows the "
  "largest drop in the study, 0.093 for names and 0.068 for common nouns. Every name interval excludes zero.")
p("An untuned baseline shows what the pretrained-encoder gap means. Before any fine-tuning, CLIP's text encoder "
  "scores 0.834 on the 53 names and 0.778 on common nouns. Fine-tuning on alt-text raises name AUC by 0.029 (95% "
  "CI 0.017 to 0.041). Fine-tuning on Florence-2 captions leaves it where it started (−0.001, CI −0.017 to 0.015), "
  "and fine-tuning on LLaMA-3 captions raises it by only 0.012. Common nouns gain 0.016 to 0.023 with every caption "
  "set. In this setup, then, the name gap is name knowledge that alt-text adds and synthetic captions do not, "
  "rather than damage done by fine-tuning.")
p("Let-It-Wag tells a related story. The untuned encoder scores 0.279 top-1 on its long-tail concepts, and "
  "fine-tuning on alt-text keeps it close to that level (0.270). Fine-tuning on synthetic captions lowers it to "
  "0.204 with Florence-2 and 0.188 with LLaMA-3. Here training on synthetic captions removes long-tail knowledge "
  "that the encoder already had. Our data cannot tell whether the missing names or the change of writing style "
  "causes this. The BERT encoders score near chance on Let-It-Wag (0.02–0.04), so it says little about them.")
p("Three checks support these results. First, on all 75 detected names, including the 22 that are not clear "
  "names, the name gaps in the primary setup are larger (0.055 with Florence-2 and 0.073 with LLaMA-3 captions). "
  "Second, removing the 177 near-duplicate test images changes no gap by more than 0.002. The "
  "bootstrap intervals cover variation across concepts, not across training seeds, so we also checked each seed "
  "on its own: every seed shows a name drop, with per-seed gaps between −0.012 and −0.051 in the multi-seed "
  "setups. Third, the "
  "common-noun result shows that the short template does not by itself favour the alt-text model. Names and "
  "common nouns also differ in frequency, tokenisation and how visible they are, so we do not treat common nouns "
  "as a full control. The evidence for a name loss is that it appears in every setup with an interval that "
  "excludes zero. We did not test the difference between the name and common-noun gaps directly, so "
  "“selective” here means that names fall clearly while common nouns do not. These model-level results concern "
  "named concepts; rare nouns are covered only at the caption level (Section IV-A).")
newimg(RFIG / "figR1_gap_by_setup.png", 6.5)
cap("Fig. 6. Change in style-free AUC when training on synthetic captions instead of alt-text (R1 − R0), for the 53 "
    "hand-checked names and 730 common nouns, in each setup. Error bars are 95% concept-bootstrap intervals.")
ttl("TABLE VIII", "Style-Free Name-Only Queries: Alt-Text (R0) Against Synthetic-Only (R1) Models")
table(["Setup", "Captions", "Seeds", "Names: R0", "Names: R1", "Names: R1 − R0 [95% CI]",
       "Common nouns: R1 − R0 [95% CI]", "Let-It-Wag top-1, R0 / R1"],
      [["CLIP + BERT", "Florence-2", "3", "0.873", "0.836", "−0.036 [−0.059, −0.016]", "−0.004 [−0.010, +0.001]", "0.020 / 0.028"],
       ["CLIP + BERT", "LLaMA-3", "3", "0.873", "0.825", "−0.048 [−0.068, −0.032]", "−0.048 [−0.055, −0.041]", "0.020 / 0.019"],
       ["CLIP + pretrained text", "Florence-2", "3", "0.863", "0.833", "−0.030 [−0.046, −0.015]", "−0.007 [−0.011, −0.002]", "0.270 / 0.204"],
       ["CLIP + pretrained text", "LLaMA-3", "3", "0.863", "0.846", "−0.017 [−0.030, −0.006]", "−0.001 [−0.005, +0.002]", "0.270 / 0.188"],
       ["SigLIP + BERT", "Florence-2", "3", "0.837", "0.811", "−0.026 [−0.046, −0.010]", "−0.002 [−0.007, +0.003]", "0.024 / 0.041"],
       ["SigLIP + BERT", "LLaMA-3", "1", "0.837", "0.744", "−0.093 [−0.124, −0.067]", "−0.068 [−0.074, −0.062]", "0.024 / 0.023"],
       ["CLIP text encoder, not fine-tuned", "–", "–", "0.834", "–", "–", "–", "0.279"]],
      [1500, 950, 650, 750, 750, 1650, 1650, 1460])
p("Queries are “a photo of {concept}.” for the 53 hand-checked names and 730 common nouns with at least five test "
  "images; AUC of 0.5 is chance. Per-concept AUCs are averaged over seeds; intervals come from 2,000 paired "
  "bootstrap resamples of concepts. R0 has three seeds in every setup. The last row is CLIP's text encoder before "
  "any fine-tuning (common nouns 0.778), the starting point of the pretrained-text setup.")
h3("F. A Human Check of the Relevance Labels")
p("The two annotators agreed on 84% of the 473 images (Cohen's kappa 0.67, and 0.89 on the 383 images where "
  "neither answered “unsure”). Their labels confirm that alt-text is a noisy guide to what an image shows. Of the "
  "test images whose alt-text mentions a name, both annotators said that only 34% actually show it, and at least "
  "one said so for 43%. Of the high-scoring images whose alt-text does not mention the name, both said 7% show "
  "it.")
p("Table IX gives the name AUC on these labels. With alt-text labels, the 20 names reproduce the main result: "
  "the models trained on synthetic captions fall 0.032 (Florence-2) and 0.054 (LLaMA-3) below the alt-text model. "
  "With strict human labels, nine names have at least three confirmed images. On them every model scores close "
  "to 0.99, and the Florence-2 model matches the alt-text model (+0.001, 95% CI −0.008 to 0.008). The LLaMA-3 "
  "model still falls behind (−0.046, CI −0.112 to −0.004). With lenient labels, over 16 names, the Florence-2 gap "
  "stays at zero and the LLaMA-3 gap shrinks to −0.019, with an interval that includes zero (−0.054 to 0.005).")
p("These results narrow the claim of Section IV-E. Where a name is visible in the image, as a logo, a car badge "
  "or a landmark, the model trained on Florence-2 captions recognises it as well as the alt-text model, and the "
  "model trained on LLaMA-3 captions does somewhat worse. Most of the Florence-2 gap therefore lies in images "
  "whose link to a name is contextual, such as a street photo labelled “London” with no landmark in view. The "
  "alt-text model learns these links because its captions state them, while models trained on synthetic captions "
  "never see them. This knowledge still matters for retrieval, since most web photos of a place do not show a "
  "famous landmark, but it is carried by the text rather than by what is visible. Part of the change also comes "
  "from which names could be checked: the nine strictly labelled names are mostly brands, and with alt-text labels "
  "they already show a smaller Florence-2 gap (−0.014) than the full set. The check is small and its AUCs are near "
  "their ceiling, so we read it as a qualification of the main result rather than a measure of its size.")
ttl("TABLE IX", "Name AUC on Alt-Text and Human Relevance Labels (CLIP + BERT, 20 Checked Names)")
table(["Labels", "Names", "R0 AUC", "Florence-2 R1 AUC", "LLaMA-3 R1 AUC", "Florence-2: R1 − R0 [95% CI]",
       "LLaMA-3: R1 − R0 [95% CI]"],
      [["Alt-text, all 20 names", "20", "0.884", "0.852", "0.830", "−0.032 [−0.082, −0.001]", "−0.054 [−0.098, −0.021]"],
       ["Alt-text, the 9 names kept under strict labels", "9", "0.909", "0.895", "0.871", "−0.014 [−0.037, +0.008]",
        "−0.038 [−0.092, +0.003]"],
       ["Human, strict (both annotators say yes)", "9", "0.987", "0.987", "0.940", "+0.001 [−0.008, +0.008]",
        "−0.046 [−0.112, −0.004]"],
       ["Human, lenient (either says yes)", "16", "0.985", "0.987", "0.966", "+0.002 [−0.003, +0.006]",
        "−0.019 [−0.054, +0.005]"]],
      [2160, 700, 800, 1050, 1050, 1800, 1800])
p("Saved text encoders of seeds 0 and 1; AUC averaged over the two. A name is used only if it has at least three "
  "relevant images under that labelling. Intervals from a bootstrap over names.")
h3("G. Preservation Strategies on the Style-Free Test")
p("Table X and Fig. 7 compare the strategies on the style-free test. With Florence-2 captions, random retention "
  "recovers the name gap slowly: 11–13% at 1% and 5% retention, 40% at 20% and 66% at 50%. Anchoring does far "
  "better. With 0.31 original words per image, anchoring alone (R8) recovers 69% of the gap, 57 points above "
  "random retention at the same budget. Random 5% with anchoring (R11) recovers 82%, and TAS (R10) 74%. Common "
  "nouns stay between 0.802 and 0.810 under all of these strategies. The word budget favours anchoring by design: "
  "anchoring spends its words almost entirely on names, while random retention spends them on whole captions. The "
  "comparison therefore shows how much name knowledge each original word buys, not that anchoring beats retention "
  "at an equal number of names kept.")
p("Anchoring, not targeting, drives the gain. TAS and its random control R11 differ by 0.003 AUC on names (95% CI "
  "−0.007 to 0.002), which makes them equivalent within the ±0.01 margin. TAS and anchoring alone are also "
  "equivalent (difference 0.002). TAS does beat random 5% without anchoring (0.022, CI 0.008 to 0.039), but only "
  "because it includes anchoring. The margin is about a quarter of the name gap, and the test covers only names "
  "with at least five test images. These are mid-frequency names rather than the rarest concepts that TAS "
  "targets, so the result shows no detectable benefit of targeting for these names, not that targeting never "
  "helps. One possible reason that targeting adds little is that the rarest concepts TAS "
  "favours appear too few times for the encoder to learn them; we have not tested this directly.")
p("A human check supports anchoring. In 100 anchored captions, both annotators judged that the image contradicts "
  "the anchored name only once (kappa 0.72). In 41 the image clearly fits the name, and in 43 neither could tell, "
  "for example a generic hotel room anchored with “Dubai”. Both found the name attached to the wrong thing in 8 "
  "captions (kappa 0.69), and both judged the rest of the caption fully right in 35 and partly right in 28 (kappa "
  "0.54). Anchoring therefore rarely adds a name that the image contradicts.")
p("The standard test misjudged anchoring. With alt-text queries, anchoring alone sat 12 points below the "
  "random-retention curve (Table V), because anchored captions keep the synthetic style while retained alt-text "
  "matches the queries. On the style-free test the same runs sit 57 points above it. Rankings of fixes made with "
  "alt-text queries should therefore be read with care.")
p("Appending the alt-text's names to the caption (R12) also helps with Florence-2 captions (53% recovery, 42 "
  "points above random retention), but not with LLaMA-3 captions (8%, 26 points below). Its interval with Florence-2 captions overlaps that of "
  "anchoring, so we do not rank the two. Names appended to a "
  "50-word LLaMA-3 caption may often fall beyond the 77-token limit and be cut. LLM fusion (R13) recovers almost "
  "none of the name gap: 2% with Florence-2 captions, with a wide interval, and −27% with LLaMA-3 captions. It "
  "also lowers common-noun AUC below the synthetic-only model with both captioners (0.774 against 0.803, and 0.747 "
  "against 0.760). These results hold for the fuser we used, a 1.5B-parameter model with one prompt; larger fusers "
  "with tuned prompts, as in [@veclip], [@capsfusion], may do better.")
p("With LLaMA-3 captions, for which no anchored captions exist, random retention works better than with Florence-2: "
  "keeping 5% of the alt-text recovers 60% of the name gap and 63% of the common-noun gap.")
newimg(RFIG / "figR2_name_recovery_vs_budget.png", 3.6)
cap("Fig. 7. Share of the style-free name gap recovered against original words kept per image (Florence-2 "
    "captions, CLIP + BERT, 53 hand-checked names). Random retention forms the grey curve; error bars are 95% "
    "concept-bootstrap intervals.")
ttl("TABLE X", "Strategies on Style-Free Name-Only Queries (CLIP + BERT)")
table(["Captions", "ID", "Strategy", "Orig. words / image", "Names AUC", "Name gap recovered [95% CI]",
       "Adv. over random (pts) [95% CI]", "Common nouns AUC"],
      [["Florence-2", "R1", "Synthetic only", "0", "0.836", "0%", "–", "0.803"],
       ["", "R3", "Random 1%", "0.11", "0.840", "11% [−1, 20]", "curve", "0.803"],
       ["", "R4", "Random 5%", "0.54", "0.841", "13% [−1, 27]", "curve", "0.806"],
       ["", "R5", "Random 20%", "2.15", "0.851", "40% [28, 54]", "curve", "0.806"],
       ["", "R5b", "Random 50%", "5.37", "0.860", "66% [52, 87]", "curve", "0.810"],
       ["", "R8", "Anchoring", "0.31", "0.861", "69% [38, 101]", "+57 [22, 91]", "0.804"],
       ["", "R11", "Random 5% + anchoring", "0.83", "0.866", "82% [52, 112]", "+64 [37, 91]", "0.808"],
       ["", "R10", "TAS", "1.07", "0.863", "74% [48, 103]", "+53 [32, 74]", "0.806"],
       ["", "R12", "Names appended", "0.31", "0.856", "53% [26, 89]", "+42 [15, 80]", "0.802"],
       ["", "R13", "LLM fusion", "2.96", "0.837", "2% [−88, 44]", "−44 [−144, 1]", "0.774"],
       ["LLaMA-3", "R1", "Synthetic only", "0", "0.825", "0%", "–", "0.760"],
       ["", "R4", "Random 5%", "0.54", "0.853", "60% [40, 85]", "curve", "0.790"],
       ["", "R5", "Random 20%", "2.15", "0.860", "74% [58, 93]", "curve", "0.796"],
       ["", "R12", "Names appended", "0.31", "0.829", "8% [−3, 23]", "−26 [−42, −10]", "0.756"],
       ["", "R13", "LLM fusion", "1.88", "0.812", "−27% [−55, −4]", "−98 [−129, −77]", "0.747"],
       ["Both", "R0", "Alt-text", "10.76", "0.873", "100%", "–", "0.807"]],
      [1000, 600, 1900, 900, 900, 1500, 1500, 1060])
p("Three seeds per strategy; 53 hand-checked names. Recovery = (s − R1) / (R0 − R1). Adv. = recovery minus that of "
  "random retention at the same budget, in points of the gap. Intervals from paired concept bootstrap. “Curve” "
  "marks the random-retention points that define the reference.")
h3("H. Trade-Off With Generic Benchmarks")
p("Synthetic captions help on Flickr30k and MS-COCO. With the BERT encoder, Flickr R@5 is 0.624 for Florence-2 "
  "captions and 0.630 for LLaMA-3 captions, against 0.514 for alt-text. COCO shows the same pattern, at 0.377 and "
  "0.385 against 0.256. Keeping more alt-text lowers these scores step by step (Table V), so preservation trades "
  "benchmark accuracy for knowledge of names. LLM fusion sits inside the trade-off curve, lower on both axes "
  "(Fig. 8). The pretrained CLIP text encoder shows almost no such cost (Flickr 0.861 against 0.855).")
p("The style finding also bears on these benchmarks. Flickr30k and COCO captions are written by people to describe "
  "what is visible, which is close to the style of synthetic captions. Part of the benchmark gain from "
  "recaptioning may therefore be a style match as well. Benchmarks of this kind reward descriptive text and "
  "contain few names, so they cannot show the loss reported in Section IV-E.")
img("fig9")
cap("Fig. 8. Name-query R@5 (alt-text queries) against zero-shot Flickr30k and MS-COCO R@5 for each strategy "
    "(Florence-2 captions).")
h3("I. Discussion")
p("The results give a consistent picture. Recaptioners describe what is visible and drop most of what is not, "
  "above all names and rare nouns. Models trained on the result lose part of their ability to recognise named "
  "things in every setup we tried, though less with a pretrained text encoder. The human check shows what kind "
  "of knowledge this is: with Florence-2 captions, it is the link between a name and images that do not visibly "
  "show it, which only the text can teach. The standard alt-text test "
  "overstates the overall loss, because it mixes style with knowledge, and it can rank fixes wrongly. Generic "
  "benchmarks point the other way, partly for reasons of style, so a dataset builder who looks only at them will "
  "see recaptioning as a pure gain.")
p("For practice, the most useful finding is that anchoring worked with our Florence-2 captioner. Asking it to "
  "mention an image's names kept most of the name knowledge at a cost of a few words per caption, without keeping "
  "the rest of the alt-text. Whether this carries over to production recaptioners is untested. Random retention "
  "of alt-text is a sound baseline and should be the reference for any fix. Targeted selection and LLM fusion did "
  "not beat it in our runs. In our captioner loop most of the loss happened in the first round, which suggests "
  "applying fixes when captions are first written.")
h3("J. Limitations")
p("The study is small by the standards of vision-language pretraining: 100,000 training images, a frozen image "
  "encoder and 650 training steps. Both image encoders were pretrained on web alt-text, so the results describe "
  "how a text encoder learns to use an image space that already encodes names, not knowledge lost in joint "
  "pretraining. The style-free test rests on 53 hand-checked names and 730 common nouns. No rare noun has enough "
  "test images, so the rare-noun claim rests on caption-level evidence only. Relevance labels come from alt-text. "
  "Our human check of them covers 20 names, of which only 9 to 16 have enough confirmed images, and its AUCs are "
  "close to their ceiling. The Florence-2 captioner is tuned "
  "for the study, anchoring was tested with it alone, LLaMA-3 is the only production recaptioner, and the fusion "
  "baseline uses one small LLM. The test names are ones the automatic detector found; since it misses about 41% "
  "of real names, mostly brands, and anchoring uses the same detector, the results describe detector-visible "
  "names. The name list and the caption-level hand check were each made by a single author; the two later checks used "
  "two annotators. Captions were cut at 77 tokens, which affects some LLaMA-3 captions and may explain part of "
  "the LLaMA-3 common-noun drop and the weak result of appended names with LLaMA-3 captions. SigLIP "
  "with LLaMA-3 captions has a single seed in the style-free test. The generational test follows one greedy "
  "Florence-2 loop and does not train downstream models. Person names are excluded throughout.")

h2("V. Conclusion")
p("This study separated two effects of recaptioning that the standard test mixes together: a change of caption "
  "style and a loss of knowledge. At the caption level, LLaMA-3 recaptions keep 6.6% of alt-text names by "
  "automatic count and 18.8% by hand check, and 2.7% of rare nouns, with rarer concepts dropped more often. With "
  "alt-text queries, models trained on synthetic captions lose 28–39% of R@5, but this gap is mostly style: on "
  "LLaMA-style queries the LLaMA-trained model scores 0.822 against 0.482 for the alt-text model. On style-free "
  "queries a smaller loss remains. Synthetic captions lower the AUC for hand-checked names by 0.036 (Florence-2) "
  "and 0.048 (LLaMA-3) in the primary setup, by 0.017–0.030 with a pretrained text encoder and by 0.026 with "
  "SigLIP, and every interval excludes zero. Against an untuned baseline, this gap is name knowledge that alt-text "
  "adds and synthetic captions do not. A blind human check shows that, with Florence-2 captions, this is the link "
  "between names and images that do not visibly show them; visible names are kept, while LLaMA-3 captions lose "
  "some of those as well. With Florence-2 captions, common nouns are kept. With our Florence-2 "
  "captioner, anchoring recovers 69% of the name gap with 0.31 original words per image, 57 points above random "
  "retention at that word budget, and annotators found that it contradicted the image in only 1 of 100 captions, while targeted selection shows no detectable benefit beyond anchoring and LLM "
  "fusion recovers 2% or less. Three generations of "
  "self-training leave the captioner's name retention flat at about 14%. Dataset builders should test recaptioned "
  "data with style-controlled queries and keep names in synthetic captions, for example by anchoring.")
p("Several questions remain open. The first is scale: the same tests should be run with more images, longer "
  "training and image encoders trained jointly with the text side. The second is the tail itself. A larger test "
  "set would allow rare nouns to be tested at the model level, and entity benchmarks such as OVEN and "
  "Encyclopedic-VQA would test names more directly. Person names, excluded here, need a study of their own. "
  "Further work should also test anchoring with production recaptioners, compare it with stronger fusion "
  "models, and build anchoring into captioners so that synthetic captions keep specific facts without losing their fluency.")
h2("Data and Code Availability")
p("The code, caption strategies, concept lists, hand-check sheets and per-run results are available at "
  "https://github.com/ahsen-dev86/gke-tas.")
B.append(("refs",))

# ------------------------------------------------------------------------------------------ citation numbers
order = []


def _scan(t):
    for k in re.findall(r"\[@([a-z0-9]+)\]", t):
        if k not in order:
            order.append(k)


for b in B:
    if b[0] in ("p", "li", "cap") or (b[0] == "table" and False):
        _scan(b[1])
    if b[0] == "table1":
        for r in TABLE1:
            if r[0] and r[0] not in order:
                order.append(r[0])
missing = set(REFS) - set(order)
assert not missing, f"never cited: {missing}"
num = {k: i + 1 for i, k in enumerate(order)}
cite = lambda t: re.sub(r"\[@([a-z0-9]+)\]", lambda m: f"[{num[m.group(1)]}]", t)

# ------------------------------------------------------------------------------------------------ the doc
d = docx.Document(str(SRC))
body = d.element.body
kids = list(body.iterchildren())
sect = kids[-1]
paras = [k for k in kids if k.tag == qn("w:p")]
tbls = [k for k in kids if k.tag == qn("w:tbl")]
has_img = [k for k in paras if k.findall(".//" + qn("w:drawing"))]
assert len(has_img) == 10, len(has_img)
IMG = dict(zip(["fig1", "fig2", "figA1", "figA4", "figA5", "figS1", "figS2", "fig7old", "fig8old", "fig9"], has_img))
REUSE = {"T1": tbls[1], "T2": tbls[2], "T3": tbls[3], "T4": tbls[4]}
LIST_PPR = copy.deepcopy(paras[11].find(qn("w:pPr")))
for k in kids[2:-1]:  # keep the title and authors; the rest is rebuilt (kept elements are re-inserted below)
    body.remove(k)


def runs(par, text, size=None):
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", cite(text)):
        if not part:
            continue
        bold, ital = part.startswith("**"), part.startswith("*") and not part.startswith("**")
        r = par.add_run(part.strip("*") if (bold or ital) else part)
        r.bold = bold or None
        r.italic = ital or None
        if size:
            r.font.size = Pt(size)


def para(text="", style=None, size=None):
    q = d.add_paragraph(style=style)
    runs(q, text, size)
    return q


def put(el):
    sect.addprevious(el)


def make_table(head, rows, widths, size):
    t = d.add_table(rows=1 + len(rows), cols=len(head))
    t.style = d.styles["Table Grid"]
    tp = t._tbl.tblPr
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    tp.append(lay)
    for j, w in enumerate(widths):
        t._tbl.tblGrid.findall(qn("w:gridCol"))[j].set(qn("w:w"), str(w))
    for i, vals in enumerate([head] + rows):
        row = t.rows[i]
        if i == 0:
            trp = row._tr.get_or_add_trPr()
            trp.append(OxmlElement("w:tblHeader"))
        for j, v in enumerate(vals):
            c = row.cells[j]
            tcp = c._tc.get_or_add_tcPr()
            tw = OxmlElement("w:tcW")
            tw.set(qn("w:w"), str(widths[j]))
            tw.set(qn("w:type"), "dxa")
            tcp.append(tw)
            if i == 0:
                sh = OxmlElement("w:shd")
                sh.set(qn("w:val"), "clear"), sh.set(qn("w:color"), "auto"), sh.set(qn("w:fill"), "F2F2F2")
                tcp.append(sh)
            cp = c.paragraphs[0]
            runs(cp, str(v), size)
            if i == 0:
                for r in cp.runs:
                    r.bold = True
    return t


for b in B:
    k = b[0]
    if k == "h2":
        para(b[1], "Heading 2")
    elif k == "h3":
        para(b[1], "Heading 3")
    elif k == "p":
        para(b[1])
    elif k == "li":
        q = para(b[1], "List Paragraph")
        q._p.remove(q._p.find(qn("w:pPr")))
        q._p.insert(0, copy.deepcopy(LIST_PPR))
    elif k == "cap":
        para("*" + b[1] + "*")
    elif k == "ttl":
        para("**" + b[1] + "**")
        para("*" + b[2] + "*")
    elif k == "img":
        put(IMG[b[1]])
    elif k == "newimg":
        q = d.add_paragraph()
        q.add_run().add_picture(str(b[1]), width=Inches(b[2]))
    elif k == "reuse":
        put(REUSE[b[1]])
    elif k == "table":
        make_table(b[1], b[2], b[3], b[4])
    elif k == "table1":
        para("**TABLE I**")
        para("*Works Cited in This Paper and the Questions They Address*")
        srt = sorted(TABLE1, key=lambda r: num[r[0]] if r[0] else 10**6)
        rows = [[f"[{num[r[0]]}]" if r[0] else "**Ours**", str(r[1]), *r[2:7], r[7]] for r in srt]
        make_table(["Ref.", "Year", "S", "T", "M", "G", "R", "Key point for this study"], rows,
                   [700, 700, 500, 500, 500, 500, 500, 5460], 8)
        para("S = studies synthetic or rewritten captions; T = long-tail or entity concepts; M = trains or evaluates "
             "vision-language models; G = training on generated data; R = provides a dataset, benchmark, model or "
             "tool. ✓ = yes; ◐ = in part; ✗ = no.")
    elif k == "refs":
        para("References", "Heading 2")
        for key in order:
            para(f"[{num[key]}] " + REFS[key])

d.save(str(OUT))
print("wrote", OUT.name, "|", len(order), "references")
