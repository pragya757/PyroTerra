import ee

PROJECT_ID = "sonic-platform-458519-a6"

try:
    ee.Initialize(project=PROJECT_ID)
    print("Google Earth Engine connected successfully!")
    print(ee.String("Hello from Earth Engine").getInfo())
except Exception as e:
    print("Connection failed:")
    print(e)
