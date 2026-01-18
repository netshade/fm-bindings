// Tool support for Foundation Models
//
// Allows Rust callers to define tools that the language model can invoke
// during generation.

use crate::error::Result;

/// Definition of a tool that can be called by the language model
///
/// Tools allow the model to execute custom logic during generation.
/// The model autonomously decides when to call tools based on their
/// name and description.
///
/// # Example
///
/// ```
/// use fm_bindings::ToolDefinition;
///
/// let definition = ToolDefinition {
///     name: "getWeather".into(),
///     description: "Return current temperature for a city. Argument: city name.".into(),
/// };
/// ```
#[derive(Debug, Clone)]
pub struct ToolDefinition {
    /// Short identifier (e.g., "getWeather", "findContact")
    ///
    /// Best practices:
    /// - Keep it short but readable as English
    /// - Avoid abbreviations
    /// - Consider using a verb (e.g., "findContact", "getWeather")
    pub name: String,

    /// One-sentence description of when to call this tool
    ///
    /// This is included in the prompt, so keep it concise.
    /// If the tool takes an argument, mention what it expects
    /// (e.g., "Return weather for a city. Argument: city name.").
    pub description: String,
}

/// Trait for implementing tools callable by the language model
///
/// Tools may be called concurrently by the model. Use interior mutability
/// (e.g., `Mutex`, `RefCell`) if you need mutable state.
///
/// # Limitations
///
/// The on-device Apple Intelligence model has significant constraints:
///
/// - **Context window**: The model has a very limited context window. Registering
///   multiple tools or tools with complex descriptions can exhaust this limit quickly.
///   For best results, use 1-2 simple tools per session.
///
/// - **Single argument**: Tools receive at most one string argument. If you need
///   multiple values, consider encoding them in a simple format (e.g., comma-separated)
///   and document this in your tool's description.
///
/// - **Session state**: Each query adds to the transcript, further reducing
///   available context. Create fresh sessions for unrelated queries.
///
/// # Example
///
/// ```no_run
/// use fm_bindings::{Tool, ToolDefinition, Result};
///
/// struct WeatherTool;
///
/// impl Tool for WeatherTool {
///     fn definition(&self) -> ToolDefinition {
///         ToolDefinition {
///             name: "getWeather".into(),
///             description: "Return current temperature for a city. Argument: city name.".into(),
///         }
///     }
///
///     fn call(&self, argument: Option<&str>) -> Result<String> {
///         let city = argument.unwrap_or("Unknown");
///         Ok(format!("{}: 22°C", city))
///     }
/// }
/// ```
pub trait Tool: Send + Sync {
    /// Returns the tool's definition
    fn definition(&self) -> ToolDefinition;

    /// Called when the model invokes this tool
    ///
    /// The argument is an optional string provided by the model.
    /// Return a string that will be fed back to the model as the tool's output.
    fn call(&self, argument: Option<&str>) -> Result<String>;
}

// =============================================================================
// Internal: Tool Registry
// =============================================================================

/// Internal registry that holds tools and dispatches calls
pub(crate) struct ToolRegistry {
    tools: Vec<Box<dyn Tool>>,
}

impl ToolRegistry {
    /// Create a new registry with the given tools
    pub(crate) fn new(tools: Vec<Box<dyn Tool>>) -> Self {
        Self { tools }
    }

    /// Get tool definitions formatted for Swift
    ///
    /// Returns a simple format: "name\tdescription\n" for each tool
    pub(crate) fn definitions_for_swift(&self) -> String {
        self.tools
            .iter()
            .map(|t| {
                let def = t.definition();
                format!("{}\t{}", def.name, def.description)
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Call a tool by index with the given optional argument
    pub(crate) fn call(&self, tool_index: usize, argument: Option<&str>) -> Result<String> {
        let tool = self.tools.get(tool_index).ok_or_else(|| {
            crate::error::Error::InternalError(format!("Invalid tool index: {}", tool_index))
        })?;

        tool.call(argument)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestTool {
        name: String,
    }

    impl Tool for TestTool {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition {
                name: self.name.clone(),
                description: "A test tool. Argument: test value.".into(),
            }
        }

        fn call(&self, argument: Option<&str>) -> Result<String> {
            let value = argument.unwrap_or("default");
            Ok(format!("Got: {}", value))
        }
    }

    #[test]
    fn test_tool_registry_call() {
        let registry = ToolRegistry::new(vec![Box::new(TestTool {
            name: "testTool".into(),
        })]);

        let result = registry.call(0, Some("hello"));
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "Got: hello");
    }

    #[test]
    fn test_tool_registry_call_no_argument() {
        let registry = ToolRegistry::new(vec![Box::new(TestTool {
            name: "testTool".into(),
        })]);

        let result = registry.call(0, None);
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "Got: default");
    }

    #[test]
    fn test_tool_registry_invalid_index() {
        let registry = ToolRegistry::new(vec![]);

        let result = registry.call(0, None);
        assert!(result.is_err());
        match result.unwrap_err() {
            crate::error::Error::InternalError(_) => {}
            _ => panic!("Expected InternalError"),
        }
    }

    #[test]
    fn test_definitions_for_swift() {
        let registry = ToolRegistry::new(vec![
            Box::new(TestTool {
                name: "tool1".into(),
            }),
            Box::new(TestTool {
                name: "tool2".into(),
            }),
        ]);

        let defs = registry.definitions_for_swift();
        assert!(defs.contains("tool1\tA test tool"));
        assert!(defs.contains("tool2\tA test tool"));
    }
}
