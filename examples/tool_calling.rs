// Example: Tool calling with custom Rust tools
//
// This example demonstrates using the `with_tools()` method to create a session
// with a custom tool that the model can invoke during generation.
//
// IMPORTANT: The on-device model has a very limited context window. For best results:
// - Use 1-2 simple tools per session
// - Keep tool descriptions concise
// - Create fresh sessions for unrelated queries
//
// Usage: cargo run --example tool_calling

use fm_bindings::{Error, LanguageModelSession, Result, Tool, ToolDefinition};

/// A simple weather tool that returns mock weather data for any city
struct WeatherTool;

impl Tool for WeatherTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "getWeather".into(),
            description: "Return current temperature for a city. Argument: city name.".into(),
        }
    }

    fn call(&self, argument: Option<&str>) -> Result<String> {
        let city = argument.ok_or_else(|| Error::InvalidInput("Missing city argument".into()))?;

        println!("[Tool called] getWeather for city: {}", city);

        // Return mock weather data
        Ok(format!(
            "The current temperature in {} is 22°C (72°F) with clear skies.",
            city
        ))
    }
}

/// A tool with no arguments that returns the current time
struct CurrentTimeTool;

impl Tool for CurrentTimeTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "getCurrentTime".into(),
            description: "Return the current time. No argument needed.".into(),
        }
    }

    fn call(&self, _argument: Option<&str>) -> Result<String> {
        println!("[Tool called] getCurrentTime");

        // Return a fixed time for demo purposes
        Ok("The current time is 3:42 PM.".into())
    }
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    println!("=== Foundation Models - Tool Calling Example ===\n");

    // Create tools - one with an argument, one without
    // Note: The on-device model has limited context; using multiple tools
    // or complex descriptions may cause "Exceeded model context window size" errors
    let tools: Vec<Box<dyn Tool>> = vec![Box::new(WeatherTool), Box::new(CurrentTimeTool)];

    println!("Registered tools: getWeather, getCurrentTime");
    println!();

    // Create a session with the tools
    // Keep instructions short to preserve context window space
    println!("Creating session with tools...");
    let session =
        LanguageModelSession::with_tools(tools, Some("You can check weather and time."))?;
    println!("Session created!\n");

    // Test the no-argument tool first
    println!("--- Time Query (no argument) ---\n");
    let prompt = "What time is it?";
    println!("Prompt: \"{}\"\n", prompt);
    let response = session.response(prompt)?;
    println!("Response:\n{}\n", response);

    // Test the weather tool (with argument)
    println!("--- Weather Query (with argument) ---\n");
    let prompt = "What's the weather like in Tokyo?";
    println!("Prompt: \"{}\"\n", prompt);
    let response = session.response(prompt)?;
    println!("Response:\n{}\n", response);

    println!("=== Complete ===");

    Ok(())
}
