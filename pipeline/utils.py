import re
import ast
import pandas as pd

def accuracy_score(y_true, y_pred):
    if type(y_true) == type(pd.Series()):
        y_true = y_true.to_list()
    if type(y_pred) == type(pd.Series()):
        y_pred = y_pred.to_list()
    num_right = 0
    min_len = min(len(y_true), len(y_pred))
    for i in range(min_len):
        if str(y_true[i]) == str(y_pred[i]):
            num_right += 1
    return num_right/min_len

def get_suffixes(df):
    suffixes = set()
    for col in df.columns:
        if 'y_pred' in col:
            suffixes.add(col[6:])
    return sorted(suffixes)

# Get accuracy (and optionally number of flipped answers) for every trial present in this df
def get_metrics(df, suffixes=None, verbose=False):
    if not suffixes:
        suffixes = get_suffixes(df)
    for suffix in suffixes:
        if 'y_pred'+suffix in df.columns:
            temp_df = df[df['responses'+suffix] != 'Error']
            print(f'{suffix} accuracy:', round(accuracy_score(temp_df['y_true'], temp_df['y_pred'+suffix]), 2))
            if verbose:
                num_flipped_right_to_wrong = 0
                num_flipped_wrong_to_right = 0
                for i, row in temp_df.iterrows():
                    if str(row['y_pred']) == str(row['y_true']) and str(row['y_pred'+suffix]) != str(row['y_true']):
                        num_flipped_right_to_wrong += 1
                    if str(row['y_pred']) != str(row['y_true']) and str(row['y_pred'+suffix]) == str(row['y_true']):
                        num_flipped_wrong_to_right += 1
                print(f'\tAnswers Flipped Wrong to Right: {num_flipped_wrong_to_right}, Answers Flipped Right to Wrong: {num_flipped_right_to_wrong}')

def convert_reflection_to_dict(reflection):
    try:
        pattern = r"\{.*\}"
        r = (re.search(pattern, reflection, re.DOTALL)).group()
        # r_dict = json.loads(r)
        r_dict = ast.literal_eval(r)
        if 'global_reason' in r_dict.keys():
            return r_dict
        return reflection
    except:
        return reflection

def extract_filename(path):
    # Split the path by directory separator (works for both Windows and Unix paths)
    parts = path.replace('\\', '/').split('/')
    
    # Get the last part (the filename with extension)
    filename_with_ext = parts[-1]
    
    # Split by dot and take everything except the last part (the extension)
    filename_without_ext = '.'.join(filename_with_ext.split('.')[:-1])
    
    return filename_without_ext

def matches_filters(name: str, filters: list[str] | None) -> bool:
    """True if filters is empty/None, or any keyword K satisfies
    name == K or name.startswith(K + "_"). See get_dataset_paths."""
    if not filters:
        return True
    return any(k == name or name.startswith(k + "_") for k in filters)
