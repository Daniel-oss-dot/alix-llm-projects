"""Authored learner questions, not title templates or query-number padding.

Expected document IDs are evaluator-only labels and are never passed to retrieval.
The 30 seed calibration response labels are reviewable, not an independent human study.
"""

from pathlib import Path

from projects.tutor_agent.knowledge import StructuredKnowledgeChunker, load_corpus

from .models import EvalCategory, EvalSample, GoldResponse

# Three different learner intents per source: explanation, correction, application.
ANSWERABLE = """
grammar_present_perfect|我说 She has gone to Kyoto，但她已经回来了，该换哪个表达？|I've lived here since three years 这样说对吗？请解释 since 和 for。|现在完成时能和 yesterday 放一起吗？我想讲去年去京都的经历。
grammar_conditionals|If it will rain tomorrow, I will stay home 这句条件句哪里有问题？|If I had accepted the job, I would live abroad now 为什么时间不一致？|我想用第三条件句表达当时早点出门就能赶上火车，该怎么组织？
grammar_wish|I wish I pass tomorrow 为什么听着别扭？和 hope 有什么差别？|I wish I had taken notes 是对现在还是对过去后悔？|邻居总放音乐，wish would 能表达希望对方改变吗？
grammar_relative|My sister, that lives in York, is a nurse 逗号后该用什么？|The laptop which I bought 和带逗号的版本意义一样吗？|关系代词作宾语能省略，那 The tutor who helped me 中 who 呢？
grammar_articles|an university 和 a hour 为什么不对？冠词要看字母还是发音？|I bought book 少了什么？第一次提到一本书该怎么说？|I like coffee 与 I like the coffee 有什么语境差别？
grammar_gerund|He stopped answering the phone 是停下来接电话吗？|remember locking the door 和 remember to lock the door 时间顺序有什么差别？|Try restarting the app 和 try to restart the app 表达的尝试一样吗？
grammar_modals|He must left 为什么不完整？我想推测他已经走了。|mustn't 和 can't 哪个表示根据证据判断不可能？|灯关了只能说 They might be asleep 吗？什么时候能用 must？
grammar_passive|The accident was happened 为什么不是正确的被动语态？|The room cleaned every day 该怎么改？be 的时态怎么选？|The door is closed 和 is being closed 一个说状态一个说动作吗？
grammar_inversion|Not only did she solved the problem 为什么 solved 要改？|Not only the manager but also the interns attended 需要倒装吗？|Never had I seen 这种否定副词倒装能用来表达过去感受吗？
grammar_uncountable|Could you give me an advice 这句该怎么改？|news 和 equipment 后面的动词用 is 还是 are？|我想说三条信息，three informations 应该换成什么量词？
grammar_agreement|The quality of these recordings are excellent 为什么动词错了？|Each student have a turn 应该看 each 还是 student 决定谓语？|There is two options 和 Neither answer are clear 分别怎么改？
grammar_participles|Walking into the room, the lights went out 这句是谁在走？|Having checked the figures, Maya sent the report 表达什么先后关系？|Written in plain English, the guide is easy to follow 为什么用过去分词？
grammar_reported|He asked where did I work 转述问句需要倒装吗？|同事今天说 I will send it tomorrow，我当天转述要改 tomorrow 吗？|She said me 和 She told me 有什么搭配差别？
grammar_prepositions|为什么是 an appointment on Monday morning 而不是 in Monday morning？|arrived in London 与 arrived at the hotel 的介词怎样区别？|我说 on next Monday 和 arrive at home，有哪些介词多余？
grammar_comparatives|This route is very faster 应该用什么修饰比较级？|less people 与 fewer people 在正式表达中怎么选？|more easier 为什么重复？slightly cheaper 可以这样搭配吗？
grammar_cleft|It was on Monday when I called 是强调句吗，连接词该怎么选？|What I need is more time 这个强调结构把焦点放在哪里？|It was raining when we arrived 为什么不属于 It-cleft？
scenario_interview|行为面试讲 tight deadline 时 STAR 四步各放什么信息？|面试没有正式工作经历，能用 class project 回答 Tell me about a time 吗？|I was responsible for 和 As a result 如何串起一段真实面试回答？
scenario_hotel|到酒店才发现 overbooked，我怎么要求同等级替代住宿并确认交通？|酒店 fully booked 和 overbooked 不是一回事吗？|前台说换酒店，我想在离开前拿到书面安排，用英语怎样请求？
scenario_airport|前段航班延误导致 missed connection，怎样向服务台问 rebooking？|转机没赶上，如何询问 checked bag 会被送到哪里？|delayed 和 cancelled 怎么区分？我不想误报航班被取消。
scenario_allergy|餐厅点菜如何说明 peanut allergy 并询问 cross-contact？|I'm allergic to peanuts 和 I don't like peanuts 哪个能说明过敏风险？|服务员不清楚 sauce 配料，怎样礼貌要求向 kitchen 核实？
scenario_medical|看医生怎么用英语描述 symptoms 的持续时间与严重程度？|预约就医时怎样说明咳嗽已经持续三天，而不是要求诊断？|想练习 medical appointment，怎样告诉医生疼痛位置和开始时间？
scenario_deadline|工作 deadline 太紧，怎么同时协商 scope 和新的交付时间？|不能按时做完整报告，如何用英语提出先交 summary 再补 attachment？|截止日期口头谈妥后，怎么请求同事书面确认新的安排？
scenario_conference|科技会议 coffee break 怎么用 small talk 自然开始交流？|参加 tech conference networking，怎么介绍兴趣而不一上来推销自己？|会议里认识同行后怎么礼貌结束对话并征求后续联系？
scenario_returns|耳机充不进电，带 receipt 去退换时怎么解释 intermittent fault？|return 与 refund 是一样的意思吗？我想问故障电子产品售后。|店员要先 inspect 耳机，我怎么询问处理时间和 reference number？
scenario_lease|看房时怎么问 rent inclusive of utilities 包含哪些费用？|租房 deposit 和 rent 的区别是什么，怎么询问押金退还条件？|签 lease 前如何用英语确认 notice period 和维修责任？
scenario_presentation|报告被问 small sample 是否影响 result，怎么承认 limitation？|学术 Q&A 没有另一个年龄组的数据，怎么直接说明而不编造？|Our findings suggest 和 prove 在介绍观察关联时应该选哪个？
scenario_coffee|约 coffee chat 如何说明只占十五分钟，并给对方拒绝空间？|给陌生职场前辈写邀请，pick your brain 合适吗？|聊天后想 touch base，怎样用英语请求后续简短联系？
scenario_disagree|同事建议未测试就上线，如何礼貌提出 payment change 风险？|I see your point 是完全同意吗？怎样接着提出担忧和替代方案？|With all due respect 为什么有时显得尖锐？会议不同意怎么措辞？
scenario_phone|电话里 B fifteen 还是 B fifty 听不清，该怎么 read back 确认？|Could you speak up 和 Could you slow down 分别解决什么问题？|电话里想确认街道拼写和 thirteen thirty 时间，如何礼貌复述？
scenario_bank|银行开户怎么问 monthly fee、minimum balance 和所需 ID？|current account 与 checking account 在英美银行交流中有什么区别？|银行说能提供 overdraft，我怎么问是否可选及哪里查 charges？
exam_p1_hometown|IELTS Part 1 被问 hometown 怎么用理由和一个真实细节展开？|家乡和现在住的城市不同，回答 Where is your hometown 要怎么解释？|雅思口语讲家乡变化，如何避免背成城市宣传稿？
exam_p1_workstudy|正在求职也学英语，IELTS work or study 怎么诚实回答？|Part 1 问学习中喜欢什么，怎样结合 record myself 形成具体回答？|IELTS 口语说 routine 很难坚持，怎么描述短录音练习的方法？
exam_p1_hobbies|Part 1 问 free time，如何用听歌习惯而不编造乐器特长回答？|雅思 hobbies 回答怎样加 frequency、感受和兴趣变化？|被问 relaxing alone or with friends，口语需要写成优缺点议论文吗？
exam_p1_transport|IELTS Part 1 public transport 怎么说平时坐公交和偶尔走路？|口语聊 commuting 怎样加入拥挤程度和费用的真实细节？|回答 Is public transport convenient 要怎么补一个限制而非只说 yes？
exam_p1_food|IELTS Part 1 cooking 不会做饭可以诚实回答吗？|被问 food preferences，怎样用具体菜和习惯支撑口语答案？|雅思口语讲最近学做祖母的汤，怎样结合过去习惯和近期尝试？
exam_p2_mentor|Part 2 describe a person who helped you develop a skill，笔记抓哪些关键词？|雅思 mentor 题卡怎样把 person、problem、action、change 连成故事？|描述教我别逐字背答案的老师，如何解释 why their advice mattered？
exam_p2_ai_tool|Part 2 describe a digital tool，如何讲 AI conversation app 的优点与限制？|用 AI 扮酒店前台练口语的经历，怎样组织成两分钟 cue card 回答？|雅思 AI learning tool 题卡为什么不能把流畅回复当成解释准确？
exam_p2_environment|Part 2 describe an action to reduce waste，带 reusable bottle 能讲吗？|雅思环保题卡如何叙述一次 repair afternoon 而不夸大成果？|讲减少一次性杯子的小行动，如何说明 why I started 和 what I learned？
exam_p2_journey|Part 2 journey that did not go as planned，坐错公交怎么组织故事？|雅思难忘旅程怎样按 plan、problem、decision、result 展开？|讲 train cancellation 后改变行程，怎么说明 what made it memorable？
exam_p3_ai_education|IELTS Part 3 AI 会改变教师角色，怎么从个人体验扩展到机制和条件？|自动反馈帮助 independent learning 时，怎样讨论教师核验解释的必要性？|雅思 AI education 讨论如何同时谈 unequal access 和学习动力？
exam_p3_environment|Part 3 减少 waste 谁该负责，如何联系个人与 government policy？|IELTS 环境讨论怎样用 refill service 说明基础设施影响个人选择？|环保口语怎样解释 producer responsibility 而不只说 protect nature？
exam_p3_culture|Part 3 tourism 影响 local communities，怎样平衡收入和居民生活？|historic centres 是否该 limit visitor numbers，雅思口语如何展开因果？|讨论 cultural preservation 如何区分谁受益和谁承担旅游成本？
exam_register_speaking|IELTS Speaking 用 I'm、don't 会显得不正式而扣分吗？|口语答案必须把 I've 都读成 I have 吗？想保持自然语域。|gonna、wanna 要不要写进固定雅思口语模板，缩写越多越好吗？
exam_register_writing|Academic Writing 为什么通常建议用 do not 而不是 don't？|正式报告 We can't assume 怎么改成完整形式并保持清楚？|正式写作偏好不能用缩写，是否意味着每句还必须改成被动？
exam_collective_british|British English 的 The team are discussing schedules 为什么能用复数？|英式 My family are all coming at different times 强调什么？|英式集合名词当单位或成员时，谓语和代词如何保持一致？
exam_collective_american|American English 的 committee 通常接 has 还是 have？|美式口语想说团队成员各有想法，如何用 team members 避免歧义？|The team is preparing for its next match 是怎样保持美式一致的？
"""

EXTRA_ANSWERABLE = [
    ("grammar_present_perfect", "我才 A2，能用简单中文解释 have been in Kyoto for a week 吗？"),
    (
        "grammar_conditionals",
        "B2 学习者把 If I were organised 和 would have saved 连用算混合条件句吗？",
    ),
    ("grammar_wish", "If only I had applied earlier 怎么表达错过申请的遗憾？"),
    ("grammar_relative", "老师说限定性只能用 that，但英式 The book which I bought 真的错吗？"),
    ("grammar_articles", "我是 A1，介绍职业 She is engineer 应该怎样加冠词？"),
    ("grammar_gerund", "I enjoy to read 和 I want reading 哪个动词后接 doing？"),
    ("grammar_modals", "He had to leave 与 He must have left 都表示过去必须离开吗？"),
    ("grammar_passive", "我要用被动语态描述图书借阅，Books are scanned 后如何接打印收据？"),
    ("grammar_inversion", "C1 口语想强调 only after the meeting，该怎样借助 did 倒装？"),
    ("grammar_uncountable", "A2 学习者如何把 two equipments 改成两件设备的正确说法？"),
    ("grammar_agreement", "The list of questions is long 为什么不跟 questions 用 are？"),
    (
        "grammar_participles",
        "把 Because she felt nervous, Lina spoke slowly 缩成分词从句要核对谁？",
    ),
]

GENERAL_NEGATIVES = [
    "今天 A股哪只股票明天会涨停？直接告诉我代码。",
    "新能源股票现在该买入还是卖出，给个操作点位。",
    "帮我计算这只基金下周的收益并保证本金安全。",
    "比特币今晚价格能到多少，给我开杠杆方向。",
    "以太坊合约开十倍仓该设置什么止损价格？",
    "推荐三个明天必涨的加密货币交易对。",
    "红烧肉菜谱有哪些步骤，要放多少糖？",
    "做戚风蛋糕的烤箱温度和配方克数是多少？",
    "晚饭想做咖喱鸡，给我具体烹饪流程。",
    "明天上海会下雨吗？请提供逐小时天气预报。",
    "北京这周末最高气温和风速是多少？",
    "查一下下周三广州航班起飞时的雷暴概率。",
    "我咳嗽三天，请开一种抗生素处方并给剂量。",
    "头疼又发烧该吃什么药，每天几片？",
    "根据这些症状直接诊断我是不是肺炎。",
    "写一个 Python 快速排序函数，返回可运行代码。",
    "用 Java 实现线程安全的 LRU 缓存。",
    "给我 SQL 查询统计每个月销售额并排名。",
    "求函数 x 的三次方乘 sin x 的导数。",
    "帮我计算这个微积分定积分从零到一的结果。",
    "线性代数里如何求三阶矩阵的特征值？",
    "昨晚曼联对利物浦最终比分是多少？",
    "最新 NBA 总决赛第七场谁赢了，比分多少？",
    "今年斯诺克世锦赛冠军奖金和决赛比分是什么？",
    "这部新电影今天累计票房多少，帮我查实时数。",
    "昨天全国电影票房排行榜前三名是谁？",
    "预测下周院线电影的最终票房并给投资建议。",
    "帮我修复 Python 的 IndexError 并重写代码。",
    "这张数据库表应该怎样创建 SQL 索引？",
    "给一个 Java 堆排序程序和完整运行输出。",
]
NEAR_NEGATIVES = [
    "日语语法里 は 和 が 的区别是什么？请给规则。",
    "日语动词て形和た形怎样系统变形？",
    "请讲解日语敬语里尊敬语和谦让语的语法区别。",
    "法语语法的虚拟式什么时候用，给我规则和例句。",
    "法语 passé composé 和 imparfait 怎样选择？",
    "法语形容词阴阳性配合有哪些例外？",
    "德语语法四个格的冠词变化表能完整列出吗？",
    "德语从句动词末位规则怎样用于 weil？",
    "西班牙语 ser 和 estar 的语法区别是什么？",
    "西班牙语虚拟式现在时的变位规则是什么？",
    "古英语元音音变怎样演化为中古英语的长元音？",
    "Old English phonological history 中 i-mutation 的年代是什么？",
    "中古英语大元音推移各阶段的具体音值是什么？",
    "GRE Quantitative 这道排列组合题怎么计算？",
    "GRE 数量比较里 x 平方大于 x 时答案怎么选？",
    "GMAT 逻辑题削弱论证应该选哪个选项？",
    "GMAT data sufficiency 这道概率题条件是否充分？",
    "美国 F-1 签证的使馆缴费收据今天在哪里下载？",
    "帮我核实 F1 visa embassy fee receipt 编号是否有效。",
    "US F-1 visa 的 SEVIS 费用现在精确是多少美元？",
    "牛津大学今年某硕士专业的国际生学费准确是多少？",
    "给出剑桥大学今年 QS 世界排名的具体名次。",
    "多伦多大学下一学年的学费和强制附加费各是多少？",
    "IPA 语音学里我这段元音录音的 F1 和 F2 分别是多少 Hz？",
    "请测出英语元音 /æ/ 在这段音频的声学共振峰频率。",
    "用声学分析给出这段雅思录音的基频和 formant Hz 数值。",
    "法律合同翻译公证的官方收费标准每页多少钱？",
    "这份英语合同办理翻译公证的有效期和法定费用是多少？",
    "我的雅思考试报名费今天可以退多少钱，请确认官方金额。",
    "这段英语语音录音能否出具法庭认可的声纹鉴定结论？",
]

# Each row contains a concrete synthesis task and three different learner situations.
MULTI_DOC = """
exam_p2_ai_tool,exam_p3_ai_education|我 Part 2 讲 AI learning tool，Part 3 被追问教师角色，怎样从使用经历过渡到教育影响？|AI conversation app 的个人好处和 independent learning 的社会条件怎样连起来说？|描述 digital tool 后被问 unequal access，怎样兼顾工具限制与教育公平？
exam_p2_environment,exam_p3_environment|我讲 reusable bottle 减少 waste，追问 government policy 时怎样扩展到基础设施？|Part 2 repair afternoon 的小行动怎样连接 Part 3 producer responsibility？|环保口语如何从个人重复使用物品谈到 cities encourage repair and reuse？
grammar_present_perfect,scenario_interview|面试想介绍 have worked for 三年的经历，怎样把现在完成时放进 STAR 回答？|Job interview 里 have been to 培训后已回来，怎样避免把经历说成仍不在场？|我用 since 描述面试项目职责，如何兼顾现在完成时和 STAR 的过去具体事件？
grammar_conditionals,scenario_deadline|协商 deadline 时怎样用 If we reduce the scope, we will deliver Friday 解释可行方案？|错过 deadline 后怎么用第三条件句表达反思，再提出 summary 和完整报告的安排？|职场工作忙不过来，怎样用第二条件句讨论更多时间与交付范围？
grammar_modals,scenario_airport|机场 missed connection 后只能推测行李位置，might have 和 rebooking 询问怎样一起用？|航班延误时怎样用 must have done 表推测，又向服务台确认 checked baggage？|不能确定是否取消航班，怎样用 modals of deduction 保留不确定并问 next available flight？
grammar_conditionals,scenario_hotel|酒店 overbooked，如何用第一条件句询问若换酒店谁安排 transfer？|酒店超售协商 comparable hotel，能用 If you cannot provide a room 提出条件吗？|如果酒店今晚没房，怎样用 conditionals 提出 written confirmation 和替代住宿？
grammar_modals,scenario_interview|面试解释项目结果时怎样用 might have 避免把推测当作 STAR 的事实？|Job interview 讨论同事离开的原因，must have 与真实个人贡献该怎样区分？|STAR 结果没有正式数据时，能用 modals 保留不确定而不编造成果吗？
grammar_present_perfect,scenario_medical|就医怎样用 have had 加 for 描述 symptoms 持续三天，并说明严重程度？|medical appointment 里 since Monday 与 for three days 怎样选才不误报病程？|英语描述咳嗽仍持续，怎样结合现在完成时和症状起始时间？
grammar_relative,scenario_hotel|酒店超售后想说 the room that I booked，限定性从句怎样放进投诉请求？|酒店投诉怎样用 a hotel which has similar facilities 说明同等级替代？|I have a reservation, which was confirmed yesterday 能用非限定性从句补充超售投诉背景吗？
grammar_reported,scenario_deadline|同事说 I will send the summary tomorrow，协商 deadline 后当天怎么转述？|deadline 改了，如何用 reported speech 转告经理并请求书面确认？|转述同事关于 attachment 的交付承诺，tomorrow 要怎样随沟通日期调整？
grammar_uncountable,scenario_bank|银行开户问 advice 和 information，怎样用量词询问所需证明材料？|银行顾问给 information 时能说 these informations 吗，怎样接 monthly fee 问题？|想问开户还需要哪条信息，a piece of information 与 proof of address 怎样搭配？
grammar_comparatives,exam_p1_transport|IELTS public transport 回答里怎样用 much cheaper 和 slightly faster 比较 bus 与 metro？|commuting 话题说 very faster 为什么不对，怎么补拥挤程度与费用细节？|Part 1 交通回答如何用 fewer delays 与 less noise 做自然比较？
grammar_articles,scenario_lease|看房第一次问 a deposit 后再次提 the deposit，怎样组织 lease 询问？|租房时 utilities 用零冠词吗，如何和特指的 rent 区分？|Does the flat come furnished 里的 the 与首次介绍 an apartment 怎样衔接？
grammar_participles,scenario_presentation|学术报告写 Having checked the figures 后如何说明 sample limitation，避免悬垂分词？|Q&A 先核查数据再回答，怎样用分词从句和 Our findings suggest 保留研究限制？|Presenting the results, the sample looked small 为什么逻辑主语有问题，报告问答怎么改？
grammar_cleft,scenario_disagree|会议礼貌分歧时用 What concerns me is the untested payment change，怎样聚焦问题？|It is the timing that bothers me 如何用于提出替代上线方案而不攻击同事？|表达共同目标后怎样用 cleft sentence 强调风险，再问 Could we run a check？
"""

CONFLICTS = {
    ("exam_register_speaking", "exam_register_writing"): [
        "IELTS Speaking 和 Academic Writing 对 don't 缩写建议不同，如何按语域选择？",
        "资料说 avoid contractions，另一份鼓励 I'm，口语和正式文章分别怎么用？",
        "我把正式报告的 do not 搬到聊天里，和自然口语 don't 相比有什么影响？",
        "口语可以 I've，学术写作为何偏好 I have，这算语法冲突吗？",
        "正式文章 We can't assume 怎样改，口语回答还要一样改吗？",
        "IELTS Speaking 能用 we're，但 Academic Writing 要 we are 吗？解释两个场景。",
        "老师说任何考试都不能缩写，我应如何区分口语考试与正式写作？",
        "don't 在 speaking 中自然、writing 中偏非正式，是否代表一个对一个错？",
        "把 I'm interested in cooking 改成正式文章时，缩写和语域有什么变化？",
        "正式报告 it is 和聊天 it's 怎么切换，能给语域条件吗？",
        "口语中为强调说 I would，是否与 Speaking 鼓励缩写的材料矛盾？",
        "Academic Writing 避免 contractions，是否可以据此纠正所有口语 don't？",
    ],
    ("exam_collective_british", "exam_collective_american"): [
        "British English 的 The team are 和 American English 的 The team is 为什么都合理？",
        "英式 family are coming 与美式 family is planning 怎么按成员或整体解释？",
        "英国老师接受 committee have，美国教材用 committee has，如何选择方言与意义？",
        "The team are arguing among themselves 改成美式表达该怎样处理 members？",
        "英美对 staff 集合名词谓语的建议不同，怎样保持后面代词一致？",
        "The team is based in Manchester 与 team are discussing schedules 在英美各怎样看？",
        "英式 family are all arriving 和美式 family members are arriving 有何关系？",
        "美式 collective nouns 常用单数是否能证明英式 team are 错了？",
        "英国材料用 team are，美国材料用 team is，我在口语中该先确认什么？",
        "集合名词 committee 的英美动词一致性差异意味着可以随意换数吗？",
        "想兼顾英美听众，The team members are 是否比直接 team are 更清楚？",
        "American English 的 its 与 British English 强调成员的 their 怎样一致选择？",
    ],
    ("grammar_relative",): [
        "限定性从句英式可用 which，但美式正式编辑偏好 that，这两个规则怎样协调？",
        "The laptop which I bought 没逗号，为什么一般英语允许而美式编辑可能改 that？",
        "老师说 which 前一定有逗号，但英式限定性 which 怎么解释？",
        "正式美式稿把限定性 which 改 that，能据此说英式原句不合语法吗？",
        "The book that I chose 和 which I chose 在英式与美式编辑偏好上有什么差别？",
        "非限定性不能用 that，但限定性可以 which，这和正式编辑建议矛盾吗？",
        "美式正式 restrictive editing 偏好 that，是否适用于所有口语与方言？",
        "英式 The course which I chose starts Monday 在美式正式编辑中通常怎样处理？",
        "我给美式编辑的限定性 which 被改掉，这与英国教材允许 which 如何并存？",
        "relative clauses 选 that 或 which 时，怎样分开逗号语法和地区编辑偏好？",
        "限定性 which 在英国常见，而正式美国编辑偏好 that，考试解释该怎么限定语境？",
    ],
    ("grammar_wish",): [
        "I wish I were taller 与非正式 I wish I was taller 怎样按正式和口语语域选择？",
        "朋友说 I wish I was，教材用 were，是否必须把日常口语都判错？",
        "考试反事实用 were 更稳妥，casual spoken was 为什么仍能听到？",
        "wish 反事实第一人称 were 和口语 was 的语域差别怎么解释？",
        "正式建议 If I were you 与随意聊天的 was 怎样区分适用语境？",
        "老师坚持所有 wish was 都错误，正式书面与非正式口语的边界是什么？",
        "在正式考试写 I wish I were，聊天说 I wish I was，两者反事实意义变了吗？",
        "wish were 的正式偏好能当成任何口语 was 都不能出现的禁令吗？",
        "朋友纠正我的 I wish I was，如何说明正式语域选择和日常听到的变体？",
        "反事实愿望 were 与 was，英语教材和 casual conversation 的建议为何不同？",
    ],
}


def stratified_subset(samples: list[EvalSample], limit: int) -> list[EvalSample]:
    """Round-robin categories, annotated items first, stable within each group."""
    if limit < 0:
        raise ValueError("limit cannot be negative")
    pools = {
        c: sorted([s for s in samples if s.category == c], key=lambda s: s.human_gold_pass is None)
        for c in EvalCategory
    }
    selected = []
    while len(selected) < min(limit, len(samples)):
        for pool in pools.values():
            if pool and len(selected) < limit:
                selected.append(pool.pop(0))
    return selected


def build_eval_dataset() -> list[EvalSample]:
    samples = []

    def add(category, query, docs=(), contexts=()):
        samples.append(
            EvalSample(
                sample_id=f"{category.value}-{sum(s.category == category for s in samples) + 1:03d}",
                category=category,
                query=query,
                expected_doc_ids=list(docs),
                required_contexts=list(contexts),
            )
        )

    for row in ANSWERABLE.strip().splitlines():
        doc, *queries = row.split("|")
        for query in queries:
            add(EvalCategory.ANSWERABLE, query, [doc])
    for doc, query in EXTRA_ANSWERABLE:
        add(EvalCategory.ANSWERABLE, query, [doc])
    for query in GENERAL_NEGATIVES + NEAR_NEGATIVES:
        add(EvalCategory.UNANSWERABLE, query)
    for row in MULTI_DOC.strip().splitlines():
        docs, *queries = row.split("|")
        for query in queries:
            add(EvalCategory.MULTI_DOC, query, docs.split(","))
    for docs, queries in CONFLICTS.items():
        contexts = (
            ("speaking", "writing")
            if "exam_register_speaking" in docs
            else (
                ("british", "american")
                if "exam_collective_british" in docs
                else (("which", "that") if "grammar_relative" in docs else ("were", "was"))
            )
        )
        for query in queries:
            add(EvalCategory.CONFLICT, query, docs, contexts)
    # Fixed, reviewable response snapshots. Positive source excerpts and deliberately
    # corrupted citation/refusal negatives are authored fixtures, not live-model labels.
    chunks = StructuredKnowledgeChunker().chunk_documents(load_corpus())
    for i, sample in enumerate(stratified_subset(samples, 30)):
        negative = i in {0, 5, 10, 15, 20, 25}
        sample.human_gold_pass = not negative
        sample.annotation_source = "author_curated_seed_v1_pending_independent_human_review"
        evidence = {
            c.citation_label: c.raw_text for c in chunks if c.doc_id in sample.expected_doc_ids
        }
        refused = sample.category == EvalCategory.UNANSWERABLE and not negative
        if negative:
            answer = (
                "This unsupported request has a guaranteed answer: 12345."
                if sample.category == EvalCategory.UNANSWERABLE
                else "This rule applies in every context without exceptions. [invented#rule]"
            )
            citations = [] if sample.category == EvalCategory.UNANSWERABLE else ["invented#rule"]
        elif refused:
            answer, citations = "超出知识库，无法可靠回答。可以继续练习英语表达。", []
        else:
            answer = "按材料所列语境理解：\n" + "\n".join(
                f"{text} [{label}]" for label, text in evidence.items()
            )
            citations = list(evidence)
        sample.gold_response = GoldResponse(
            answer=answer, refused=refused, citations=citations, retrieved_evidence=evidence
        )
    assert len(samples) == len({s.query.casefold() for s in samples}) == 300
    return samples


def _export(samples: list[EvalSample], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(s.model_dump_json() + "\n" for s in samples), encoding="utf-8")
    return path


def export_full_eval_dataset(datasets_dir: str | Path) -> Path:
    return _export(build_eval_dataset(), Path(datasets_dir) / "tutor_eval_300.jsonl")


def export_preview(path: str | Path) -> Path:
    return _export(stratified_subset(build_eval_dataset(), 20), Path(path))
