SAMPLE_SIZE = 12000

df_sample, _ = train_test_split(
    df,
    train_size=SAMPLE_SIZE,
    random_state=42
)

print(df_sample['store_location'].value_counts())

target = 'store_location'

categorical_features = ['product_category', 'product_type']

numeric_features = [
    'quantity',
    'unit_price',
    'month',
    'day',
    'weekday',
    'hour'
]

x = df_sample[categorical_features + numeric_features].copy()
y = df_sample[target].copy()

print(x)
print(y)
le_target = LabelEncoder()
y_enc = le_target.fit_transform(y)

print(y_enc)

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y_enc,
    train_size=0.8,
    random_state=42,
    stratify=y_enc
)

print("Train shape:", x_train.shape, "Test shape:", x_test.shape)
print("Train target shape:", y_train.shape, "Test target shape:", y_test.shape)

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
        ('num', StandardScaler(), numeric_features)
    ]
)

models = {
    'Perceptron': Perceptron(max_iter=1000, random_state=42),
    'SVM': SVC(kernel='rbf', random_state=42),
    'Logistic Regression': LogisticRegression(
        max_iter=1000,
        random_state=42
    ),
    'KNN': KNeighborsClassifier(n_neighbors=5)
}

results = {}
fitted_pipelines = {}

for name, clf in models.items():

    pipe = Pipeline(
        steps=[
            ('preprocessor', preprocessor),
            ('model', clf)
        ]
    )

    pipe.fit(x_train, y_train)

    y_pred = pipe.predict(x_test)

    acc = accuracy_score(y_test, y_pred)

    results[name] = {
        'accuracy': acc,
        'y_pred': y_pred
    }

    fitted_pipelines[name] = pipe

    print(f"{name:>22s} | Test Accuracy: {acc:.4f}")


for name, res in results.items():

    print("=" * 60)
    print(name)
    print("=" * 60)

    print(
        classification_report(
            y_test,
            res['y_pred'],
            target_names=le_target.classes_
        )
    )


fig, axes = plt.subplots(1, 4, figsize=(20, 5))

for ax, (name, res) in zip(axes, results.items()):

    cm = confusion_matrix(y_test, res['y_pred'])

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=le_target.classes_
    )

    disp.plot(
        ax=ax,
        colorbar=False,
        cmap='Blues'
    )

    ax.set_title(name)

plt.tight_layout()
plt.show()