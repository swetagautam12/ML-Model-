# Choose the variable you want to inspect (e.g., air temperature)
# Replace 't2m' with the actual variable name in your file if different
variable_name = 't2m'  # Common name for 2-meter temperature
if variable_name in ds.variables:
    print(f"\n🔍 First 10 entries of variable '{variable_name}':")
    print(ds[variable_name].values.flatten()[:10])  # Flatten in case it's multidimensional
else:
    print(f"\n❌ Variable '{variable_name}' not found in the dataset.")
    print(f"Available variables: {list(ds.variables)}")