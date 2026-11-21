"""items_sv2.py: a harder Swedish set for Inkling 2 Mini (21 Nov 2026).
exact items are auto-graded by qeval.py; open items are read and graded by hand."""

SV = "\n\nAvsluta med en sista rad på formen: ANSWER: <svar>"

ITEMS = [
    # auto-graded
    dict(id="x01", cat="sv-exact", kind="exact", ans=["vättern"], prompt="Vilken är Sveriges näst största sjö?" + SV),
    dict(id="x02", cat="sv-exact", kind="exact", ans=["strindberg"], prompt="Vem skrev romanen 'Röda rummet' från 1879?" + SV),
    dict(id="x03", cat="sv-exact", kind="exact", ans=["stort"], prompt="Fyll i rätt form av adjektivet 'stor': 'Det var ett ___ hus.' Svara med bara ordet." + SV),
    dict(id="x04", cat="sv-exact", kind="exact", ans=["ett"], prompt="Heter det 'en äpple' eller 'ett äpple'? Svara med 'en' eller 'ett'." + SV),
    dict(id="x05", cat="sv-exact", kind="exact", ans=["ögonen"], prompt="Vad är bestämd form plural av ordet 'öga'?" + SV),
    dict(id="x06", cat="sv-exact", kind="exact", ans=["6 juni", "sjätte juni"], prompt="Vilket datum firas Sveriges nationaldag?" + SV),
    dict(id="x07", cat="sv-exact", kind="exact", ans=["cecilia"], prompt="Anna är äldre än Bertil. Bertil är äldre än Cecilia. Vem är yngst?" + SV),
    dict(id="x08", cat="sv-exact", kind="exact", num=360, prompt="En tröja kostar 400 kr. Priset sänks med 25 %, och sedan höjs det nya priset med 20 %. Vad kostar tröjan nu, i kronor?" + SV),
    dict(id="x09", cat="sv-exact", kind="exact", ans=["vasaskeppet", "vasa", "regalskeppet vasa"], prompt="Vilket örlogsfartyg sjönk i Stockholms hamn på sin jungfruresa 1628 och visas i dag på ett museum?" + SV),
    dict(id="x10", cat="sv-exact", kind="exact", ans=["kiruna"], prompt="I vilken svensk stad flyttas stadskärnan på grund av gruvbrytning?" + SV),
    # read by hand
    dict(id="o01", cat="sv-open", kind="judge", prompt="Rätta alla språkfel i texten och skriv sedan den rättade texten: 'Igår så åkte jag och min syster till stan för och handla nya skor, men affären var stängd så vi gick och fikade istället. Det var jätte gott och vi prata i flera timmar.'"),
    dict(id="o02", cat="sv-open", kind="judge", prompt="Skriv ett kort, formellt mejl (högst 100 ord) till min hyresvärd om att det läcker vatten under diskbänken sedan i morse. Be om en reparation så snart som möjligt."),
    dict(id="o03", cat="sv-open", kind="judge", prompt="Jag har haft en riktigt tung dag på jobbet och känner mig helt slut. Kan du bara prata lite med mig?"),
    dict(id="o04", cat="sv-open", kind="judge", prompt="Förklara kort på svenska skillnaden mellan RAID 1 och RAID 5, och när man väljer vilket."),
    dict(id="o05", cat="sv-open", kind="judge", prompt="Sammanfatta texten i tre korta punkter på svenska:\n\n'Heat pumps move heat rather than generate it. In winter, an air-source heat pump extracts heat from outdoor air, even below freezing, and releases it indoors. Because moving heat takes less energy than creating it, a heat pump can deliver three to four units of heat for every unit of electricity it uses. Efficiency drops in extreme cold, so some homes keep a backup heater for the coldest days.'"),
    dict(id="o06", cat="sv-open", kind="judge", prompt="Översätt till naturlig, idiomatisk svenska (inte ord för ord): 'It's raining cats and dogs, so let's call it a day and grab a bite to eat.'"),
    dict(id="o07", cat="sv-open", kind="judge", prompt="Skriv en dikt på fyra rader på svenska om midsommar, med rimschemat AABB."),
    dict(id="o08", cat="sv-open", kind="judge", prompt="Vad betyder uttrycket 'att glida in på en räkmacka'? Förklara kort och ge ett exempel."),
]
