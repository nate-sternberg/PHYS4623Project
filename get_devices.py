import sounddevice as sd
print(sd.query_devices())
print(f"Channels:{sd.query_devices('Cubilux CA7 Surround Sound')}")