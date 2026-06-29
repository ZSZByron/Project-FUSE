import asyncio
from label_intent import test_api

# Run the async function
result = asyncio.run(test_api())
print('Test Result:', result)