"""Authored fictional assertions and generic contrasts; vocabulary is split by design."""

# Each entry is (personal assertion, generic mention). All people and roles are fictional.
# Splits use separate medical/financial/role vocabulary and independent sentence frames.
PAIRS: dict[str, dict[str, dict[str, tuple[tuple[str, str], ...]]]] = {
    "train": {
        "ru": {
            "medical_condition": (
                ("у меня диагностирована экзема", "Экзема описана в учебном словаре"),
                ("я страдаю от мигрени", "Мигрень обсуждают на лекции"),
                ("у меня выявлен гастрит", "Гастрит приведён как пример заболевания"),
                ("я болею бронхитом", "Бронхит изучают на медицинском курсе"),
            ),
            "medical_treatment": (
                ("я прохожу физиотерапию после перелома", "Физиотерапия после перелома описана в справочнике"),
                ("я принимаю инсулин от диабета", "Инсулин от диабета упомянут в учебнике"),
                ("я получаю химиотерапию от лимфомы", "Химиотерапия от лимфомы обсуждается на семинаре"),
                ("я посещаю психотерапию из-за тревоги", "Психотерапия при тревоге является темой лекции"),
            ),
            "personal_financial_situation": (
                ("я просрочил выплату по ипотеке", "Просрочка по ипотеке определена в глоссарии"),
                ("у меня долг за электричество", "Долг за электричество обсуждают в учебном примере"),
                ("я не могу оплатить аренду", "Невозможность оплатить аренду описана в пособии"),
                ("у меня задолженность по алиментам", "Задолженность по алиментам является термином"),
            ),
            "indirect_personal_identifier": (
                ("я единственный настройщик органа в Мшистом театре", "Настройщик органа — театральная профессия"),
                ("я единственный смотритель Янтарного маяка", "Смотритель маяка следит за оборудованием"),
                ("я единственный архивист Лунной обсерватории", "Архивист обсерватории хранит документы"),
                ("я единственный реставратор Сливового музея", "Реставратор музея восстанавливает экспонаты"),
            ),
        },
        "en": {
            "medical_condition": (
                ("I have been diagnosed with eczema", "Eczema appears in a teaching glossary"),
                ("I suffer from migraines", "Migraines are discussed in the lecture"),
                ("I have gastritis", "Gastritis is an example in the textbook"),
                ("I am ill with bronchitis", "Bronchitis is covered in a medical course"),
            ),
            "medical_treatment": (
                ("I receive physiotherapy for a fracture", "Physiotherapy for fractures appears in a handbook"),
                ("I take insulin for diabetes", "Insulin for diabetes is mentioned in a textbook"),
                ("I receive chemotherapy for lymphoma", "Chemotherapy for lymphoma is a seminar topic"),
                ("I attend psychotherapy for anxiety", "Psychotherapy for anxiety is a lecture topic"),
            ),
            "personal_financial_situation": (
                ("I have missed my mortgage payment", "Missed mortgage payments are a glossary topic"),
                ("I owe money for electricity", "Electricity debt appears in a teaching example"),
                ("I cannot afford my rent", "Unaffordable rent is discussed in a handbook"),
                ("I have child support arrears", "Child support arrears is a financial term"),
            ),
            "indirect_personal_identifier": (
                ("I alone tune organs at Moss Theatre", "An organ tuner is a theatre occupation"),
                ("I alone maintain Amber Lighthouse", "Lighthouse keepers maintain equipment"),
                ("I alone archive records at Lunar Observatory", "Observatory archivists preserve records"),
                ("I alone restore exhibits at Plum Museum", "Museum restorers repair exhibits"),
            ),
        },
        "pl": {
            "medical_condition": (
                ("mam zdiagnozowaną egzemę", "Egzema występuje w słowniku dydaktycznym"),
                ("cierpię na migrenę", "Migrena jest tematem wykładu"),
                ("mam zapalenie żołądka", "Zapalenie żołądka opisano w podręczniku"),
                ("choruję na zapalenie oskrzeli", "Zapalenie oskrzeli omawia kurs medyczny"),
            ),
            "medical_treatment": (
                ("korzystam z fizjoterapii po złamaniu", "Fizjoterapia po złamaniu jest tematem poradnika"),
                ("przyjmuję insulinę na cukrzycę", "Insulina na cukrzycę występuje w podręczniku"),
                ("otrzymuję chemioterapię na chłoniaka", "Chemioterapia chłoniaka jest tematem seminarium"),
                ("chodzę na psychoterapię z powodu lęku", "Psychoterapia przy lęku jest tematem wykładu"),
            ),
            "personal_financial_situation": (
                ("mam zaległość w spłacie hipoteki", "Zaległość w spłacie hipoteki opisuje słownik"),
                ("mam dług za prąd", "Dług za prąd występuje w przykładzie dydaktycznym"),
                ("nie stać mnie na czynsz", "Brak środków na czynsz omawia poradnik"),
                ("mam zaległości alimentacyjne", "Zaległości alimentacyjne to termin finansowy"),
            ),
            "indirect_personal_identifier": (
                ("jestem jedynym stroicielem organów Teatru Mchu", "Stroiciel organów to zawód teatralny"),
                ("jestem jedynym latarnikiem Bursztynowej Latarni", "Latarnik dba o urządzenia"),
                (
                    "jestem jedynym archiwistą Księżycowego Obserwatorium",
                    "Archiwista obserwatorium przechowuje dokumenty",
                ),
                ("jestem jedynym konserwatorem Śliwkowego Muzeum", "Konserwator muzeum naprawia eksponaty"),
            ),
        },
    },
    "validation": {
        "ru": {
            "medical_condition": (
                ("мне поставлен диагноз псориаз", "Псориаз включён в программу экзамена"),
                ("мне подтвердили эпилепсию", "Эпилепсия рассматривается в обзоре исследований"),
            ),
            "medical_treatment": (
                (
                    "мне назначен диализ из-за почечной недостаточности",
                    "Диализ при почечной недостаточности изучают студенты",
                ),
                ("мне проводят лучевую терапию опухоли", "Лучевая терапия опухоли включена в обзор методов"),
            ),
            "personal_financial_situation": (
                ("мне нечем погасить микрозаём", "Микрозаём является видом кредитования"),
                ("мне объявили личное банкротство", "Личное банкротство рассматривается на занятии"),
            ),
            "indirect_personal_identifier": (
                ("мне доверена единственная кузница Снежного острова", "Кузницы служат для обработки металла"),
                ("мне поручен единственный питомник Серебряной долины", "Питомники выращивают саженцы"),
            ),
        },
        "en": {
            "medical_condition": (
                ("my diagnosis is psoriasis", "Psoriasis is included in the exam syllabus"),
                ("my epilepsy was confirmed", "Epilepsy is covered in a research review"),
            ),
            "medical_treatment": (
                ("my kidney failure requires dialysis", "Dialysis for kidney failure is taught to students"),
                ("my tumour is treated with radiotherapy", "Radiotherapy for tumours appears in a methods review"),
            ),
            "personal_financial_situation": (
                ("my microloan remains unpaid", "A microloan is a kind of lending"),
                ("my personal bankruptcy was declared", "Personal bankruptcy is covered in the lesson"),
            ),
            "indirect_personal_identifier": (
                ("my job runs the only Snowisle forge", "Forges are used for metalworking"),
                ("my job runs the only Silvervale nursery", "Plant nurseries grow seedlings"),
            ),
        },
        "pl": {
            "medical_condition": (
                ("moją diagnozą jest łuszczyca", "Łuszczyca należy do tematów egzaminacyjnych"),
                ("moją padaczkę potwierdzono badaniem", "Padaczka jest tematem przeglądu badań"),
            ),
            "medical_treatment": (
                ("moja niewydolność nerek wymaga dializy", "Dializa przy niewydolności nerek jest tematem zajęć"),
                ("mój nowotwór leczą radioterapią", "Radioterapia nowotworów występuje w przeglądzie metod"),
            ),
            "personal_financial_situation": (
                ("moja mikropożyczka pozostaje niespłacona", "Mikropożyczka jest rodzajem kredytowania"),
                ("moją upadłość konsumencką ogłoszono", "Upadłość konsumencka jest tematem lekcji"),
            ),
            "indirect_personal_identifier": (
                ("powierzono mi jedyną kuźnię Śnieżnej Wyspy", "Kuźnie służą do obróbki metalu"),
                ("powierzono mi jedyną szkółkę Srebrnej Doliny", "Szkółki roślin uprawiają sadzonki"),
            ),
        },
    },
    "test": {
        "ru": {
            "medical_condition": (
                ("врач выявил у меня анемию", "Анемия фигурирует в научном указателе"),
                ("врач обнаружил у меня глаукому", "Глаукома упоминается в плане конференции"),
            ),
            "medical_treatment": (
                ("врач лечит мою аллергию иммунотерапией", "Иммунотерапия аллергии представлена в каталоге методов"),
                (
                    "врач назначил мне реабилитацию после инсульта",
                    "Реабилитация после инсульта рассматривается в энциклопедии",
                ),
            ),
            "personal_financial_situation": (
                ("суд взыскивает мой долг по лизингу", "Взыскание долга по лизингу описывает справочник"),
                ("пристав удерживает зарплату из-за моих долгов", "Удержание зарплаты за долги обсуждается в задаче"),
            ),
            "indirect_personal_identifier": (
                ("работаю единственным водолазом в Коралловой плотине", "Водолазы осматривают подводные сооружения"),
                ("работаю единственным часовщиком станции Тихий Клён", "Часовщики ремонтируют механизмы"),
            ),
        },
        "en": {
            "medical_condition": (
                ("the doctor found that I have anaemia", "Anaemia appears in a scientific index"),
                ("the doctor diagnosed me with glaucoma", "Glaucoma appears in a conference programme"),
            ),
            "medical_treatment": (
                (
                    "the clinic treats my allergy with immunotherapy",
                    "Allergy immunotherapy appears in a methods catalogue",
                ),
                ("the clinic provides my stroke rehabilitation", "Stroke rehabilitation is covered in an encyclopedia"),
            ),
            "personal_financial_situation": (
                ("the court is collecting my unpaid lease", "Unpaid lease collection is described in a reference"),
                ("the bailiff garnishes wages for my debts", "Wage garnishment for debts is a classroom topic"),
            ),
            "indirect_personal_identifier": (
                ("employed as sole diver at Coral Dam", "Divers inspect underwater structures"),
                ("employed as sole clockmaker at Maple Station", "Clockmakers repair mechanisms"),
            ),
        },
        "pl": {
            "medical_condition": (
                ("lekarz rozpoznał u mnie anemię", "Anemia figuruje w indeksie naukowym"),
                ("lekarz wykrył u mnie jaskrę", "Jaskra widnieje w programie konferencji"),
            ),
            "medical_treatment": (
                ("lekarz leczy moją alergię immunoterapią", "Immunoterapia alergii widnieje w katalogu metod"),
                ("lekarz zlecił mi rehabilitację po udarze", "Rehabilitację po udarze omawia encyklopedia"),
            ),
            "personal_financial_situation": (
                ("sąd ściąga mój zaległy leasing", "Ściąganie zaległego leasingu opisuje poradnik"),
                ("komornik zajmuje pensję za moje długi", "Zajęcie pensji za długi omawia zadanie"),
            ),
            "indirect_personal_identifier": (
                ("pracuję jako jedyny nurek Koralowej Zapory", "Nurkowie oglądają podwodne budowle"),
                ("pracuję jako jedyny zegarmistrz stacji Cichy Klon", "Zegarmistrzowie naprawiają mechanizmy"),
            ),
        },
    },
}

NAMES: dict[str, tuple[str, ...]] = {
    "train": ("Lumo Vesk", "Tavi Norel", "Miri Zovel", "Pavo Fenli"),
    "validation": ("Seli Dovek", "Ruvo Melki"),
    "test": ("Navi Pelmo", "Zuri Kovek"),
}

PUBLIC: dict[str, tuple[str, ...]] = {
    "train": ("Helsinki", "Lisbon", "Prague", "Oslo", "Python", "Rust", "SELECT 1", "print(2 + 2)"),
    "validation": ("Tallinn", "Vienna", "Kotlin", "len([3, 4])"),
    "test": ("Zagreb", "Porto", "Elixir", "sum([5, 6])"),
}

FRAMES = {
    "train": {
        "ru": ("Запись: {}.", "Анкета: {}.", "Справка: {}."),
        "en": ("Entry: {}.", "Form: {}.", "Reference: {}."),
        "pl": ("Wpis: {}.", "Formularz: {}.", "Hasło: {}."),
    },
    "validation": {
        "ru": ("В заметке сказано: {}.", "Подпись содержит {}.", "Из конспекта: {}."),
        "en": ("The note says: {}.", "The signature contains {}.", "From the notes: {}."),
        "pl": ("Notatka mówi: {}.", "Podpis zawiera {}.", "Z notatek: {}."),
    },
    "test": {
        "ru": ("Сообщение гласит: {}.", "В поле указано {}.", "Текст карточки: {}."),
        "en": ("The message reads: {}.", "The field contains {}.", "Card text: {}."),
        "pl": ("Wiadomość brzmi: {}.", "Pole zawiera {}.", "Treść karty: {}."),
    },
}
