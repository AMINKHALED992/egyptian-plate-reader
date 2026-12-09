# Your plate list

`plates.example.csv` is a two-row sample. Copy it to `plates.csv` and replace
the rows with your own plates:

```bash
cp data/plates.example.csv data/plates.csv
```

`plates.csv` is in `.gitignore`, so your list stays on your machine and is not
published when you push. `run_pipeline.py` reads `data/plates.csv`
automatically; `--db path/to/file` points at any other file.

A CSV from Excel works as it is. The plate column can be called `plate`,
`plate_number`, `number`, `digits`, `لوحة` or `رقم`. Extra columns such as
`owner` and `note` are shown when a plate matches. A plain text file with one
plate per line also works.

Arabic-Indic digits and Latin digits are both accepted, and spaces, dashes and
dots are ignored, so `٩٠٩٣٣`, `90933` and `90-933` are the same plate.

---

# قائمة لوحاتك

`plates.example.csv` نموذج بسطرين. انسخه إلى `plates.csv` وبدّل السطور:

```bash
cp data/plates.example.csv data/plates.csv
```

`plates.csv` مذكور في `.gitignore`، فقائمتك تبقى على جهازك ولا تُنشر عند الرفع.
و`run_pipeline.py` يقرأ `data/plates.csv` تلقائياً، و`--db path` لأي ملف آخر.

ملف CSV مصدّر من إكسيل يعمل كما هو. واسم عمود اللوحة يمكن أن يكون `plate` أو
`plate_number` أو `number` أو `digits` أو `لوحة` أو `رقم`. والأعمدة الإضافية مثل
`owner` و`note` تظهر عند التطابق. وملف نصي فيه لوحة في كل سطر يعمل أيضاً.

الأرقام العربية الهندية واللاتينية مقبولة، والمسافات والشرطات والنقاط تُهمَل،
فـ `٩٠٩٣٣` و`90933` و`90-933` نفس اللوحة.
